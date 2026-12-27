//! The Vulkan instance the runtime creates, and the physical devices it lists.

use crate::device::{lock, Teardowns};
use crate::error::Error;
use crate::floor;
use ash::vk;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Held for the calls in which the Vulkan loader loads and unloads drivers, the listing of the
/// instance extensions, `vkCreateInstance` and `vkDestroyInstance`, and while nothing else is waited
/// for: so no two of the runtime's run at once in a process. Vulkan asks for no such order (each
/// external synchronization it names is of one instance), but on NVIDIA's Linux driver (620.85.02) a
/// process whose threads make and drop instances at once has crashed inside them, and one that holds
/// a lock around the listing and the creation alone still has. It costs a wait where an instance
/// starts or ends beside another's start or end, and nothing between.
static LOADING: Mutex<()> = Mutex::new(());

/// No Metal counterpart: Metal has no instance. The Vulkan instance the runtime creates for its
/// devices, at the floor's version ([`floor::VERSION`]) with the floor's instance extensions
/// ([`floor::INSTANCE_EXTENSIONS`]), and those of [`floor::OPTIONAL_INSTANCE_EXTENSIONS`] and the
/// consumer's that the loader offers. Where the loader offers `VK_KHR_portability_enumeration`, it
/// lists portability devices too (`VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`), each
/// checked against the floor as any other.
///
/// A cheap handle: clones share one instance, which lives until the last clone, and the last
/// [`PhysicalDevice`] and [`Device`](crate::Device) made from it, are dropped. Whatever the
/// consumer makes with [`Instance::raw`] (a window surface) it destroys before that, and it waits
/// for its devices' teardowns ([`Instance::wait_until_devices_torn_down`]) before it drops its
/// last handle.
///
/// Instances may be made and dropped on any threads: the calls that load and unload the drivers run
/// one at a time in the process, so one instance's making can wait for another's making or
/// destruction, once, and nothing that a device does waits for them. An instance the consumer makes
/// itself is not among them.
#[derive(Clone)]
pub struct Instance {
    pub(crate) shared: Arc<Shared>,
}

pub(crate) struct Shared {
    entry: ash::Entry,
    instance: ash::Instance,
    extensions: Vec<CString>,
    /// For the device tests: where set, the instance's destruction takes the barrier and meets
    /// the test at it twice before `vkDestroyInstance`, once parked and once released.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) park_destroy: std::sync::Mutex<Option<Arc<std::sync::Barrier>>>,
    /// Its devices not yet torn down, which each device's core counts itself among.
    teardowns: Arc<Teardowns>,
}

impl Instance {
    /// Loads the Vulkan loader and creates the instance with the floor's instance extensions, the
    /// portability listing where the loader offers it, and each of `extensions` the loader
    /// offers: the window system's (such as `VK_KHR_xlib_surface` or `VK_KHR_win32_surface`) and
    /// any other the consumer uses. A name the floor already lists, or listed twice, is enabled
    /// once. [`Instance::extensions`] says which were enabled; the consumer names an extension's
    /// dependencies too. The instance is created with every one of them at once. Only where that is
    /// refused for an extension the loader does not offer are the offered ones listed, and the
    /// instance is created with those. The loader loads the drivers the system installed;
    /// [`Instance::with_drivers`] gives it the consumer's own instead.
    ///
    /// The loader is the first of the platform's standard names that the system's library search
    /// finds: `vulkan-1.dll` on Windows, `libvulkan.dylib` then `libvulkan.1.dylib` on macOS,
    /// `libvulkan.so.1` then `libvulkan.so` elsewhere. The runtime searches no directory of its
    /// own and reads no variable; [`Instance::with_drivers`] takes the consumer's loader instead.
    ///
    /// Err: [`Error::Loader`] where no loader loads; [`Error::Vulkan`] where the instance is not
    /// made, the floor's extensions missing among the causes (`VK_ERROR_EXTENSION_NOT_PRESENT`).
    pub fn new(extensions: &[&CStr]) -> Result<Instance, Error> {
        // SAFETY: no loader and no driver is given.
        unsafe { Instance::with_drivers(None, extensions, &[]) }
    }

    /// No Metal counterpart (Metal is part of the system): [`Instance::new`], with the library at
    /// `loader` the Vulkan loader, alone, where the consumer gives one (such as the loader its own
    /// distribution ships), and with `drivers` the only Vulkan drivers the loader loads, where any
    /// is given. Each is a driver the consumer loaded itself, from its own distribution, given by
    /// its `vkGetInstanceProcAddr`: for a driver built for the Vulkan loader, the
    /// `vk_icdGetInstanceProcAddr` it exports. The
    /// instance then enables `VK_LUNARG_direct_driver_loading` and gives the loader the list in
    /// its exclusive mode (`VK_DIRECT_DRIVER_LOADING_MODE_EXCLUSIVE_LUNARG`): no driver the system
    /// installed, or that the loader's variables name, is loaded. An instance extension is offered
    /// where one of the drivers lists it, as the loader does not ask such drivers for theirs, or,
    /// for one the loader implements itself (`VK_KHR_portability_enumeration`: "This extension is
    /// implemented in the loader"), where the loader lists it. The loader's own list also holds
    /// the extensions of the drivers its manifests name, which the exclusive mode does not load,
    /// so no other extension counts for being on it. With drivers the extensions are therefore listed
    /// ahead of the creation, once of the loader and once of each driver. With no loader and no
    /// driver, it is [`Instance::new`].
    ///
    /// Err: as [`Instance::new`], [`Error::Loader`] where the library at `loader` does not load;
    /// [`Error::NoDirectDriverLoading`] where a driver is given and the loader does not offer
    /// `VK_LUNARG_direct_driver_loading`.
    ///
    /// # Safety
    ///
    /// `loader`, where given, is a Vulkan loader, whose loading runs its initialisation and
    /// nothing else. Each of `drivers` is a Vulkan driver's `vkGetInstanceProcAddr`, whose library
    /// stays loaded while the instance, or anything made from it, lives.
    pub unsafe fn with_drivers(
        loader: Option<&Path>,
        extensions: &[&CStr],
        drivers: &[vk::PFN_vkGetInstanceProcAddr],
    ) -> Result<Instance, Error> {
        // SAFETY: the loader at the caller's path is one, by the caller.
        let entry = unsafe { load(loader) }.map_err(Error::Loader)?;
        // SAFETY: the loader is loaded; the drivers are the caller's.
        unsafe { Instance::made(entry, extensions, drivers) }
    }

    /// [`Instance::with_drivers`] with the loader of `entry`.
    ///
    /// Without drivers it creates first and lists the extensions only after
    /// `VK_ERROR_EXTENSION_NOT_PRESENT`: the loader goes through every installed driver at the
    /// listing and again at the creation, which takes a name only where a driver, an enabled layer or
    /// the loader itself lists it, so one that succeeds says that each name is offered.
    ///
    /// # Safety
    ///
    /// As [`Instance::with_drivers`]'s, for `entry`'s loader, which stays loaded while `entry` lives.
    pub(crate) unsafe fn made(
        entry: ash::Entry,
        extensions: &[&CStr],
        drivers: &[vk::PFN_vkGetInstanceProcAddr],
    ) -> Result<Instance, Error> {
        let loading = lock(&LOADING);
        let mut names = each_once(extensions, |_, _| true);
        // Which names the given drivers offer, and whether the loader takes drivers at all, the lists
        // alone say.
        let first = (drivers.is_empty())
            // SAFETY: the loader is loaded, and no driver is given.
            .then(|| unsafe { create(&entry, &names, &[]) });
        let made = match first {
            None | Some(Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT)) => {
                // SAFETY: the loader is loaded.
                let loader = unsafe { listed(&entry, EXTENSIONS) }?;
                let mut offered = Vec::new();
                for &driver in drivers {
                    // SAFETY: by the caller, a driver's `vkGetInstanceProcAddr`, which answers the
                    // global commands for no instance.
                    let own = unsafe {
                        ash::Entry::from_static_fn(ash::StaticFn {
                            get_instance_proc_addr: driver,
                        })
                    };
                    // SAFETY: the driver is loaded, by the caller.
                    offered.extend(unsafe { listed(&own, EXTENSIONS) }?);
                }
                names = enabled(&loader, &offered, extensions, !drivers.is_empty())?;
                // SAFETY: the loader is loaded, and each driver, by the caller.
                unsafe { create(&entry, &names, drivers) }
            }
            Some(made) => made,
        };
        let instance = made.map_err(Error::vulkan("vkCreateInstance"))?;
        drop(loading);
        Ok(Instance {
            shared: Arc::new(Shared {
                entry,
                instance,
                extensions: names,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                park_destroy: std::sync::Mutex::new(None),
                teardowns: Arc::default(),
            }),
        })
    }

    /// No Metal counterpart: the instance extensions enabled, the floor's first.
    pub fn extensions(&self) -> &[CString] {
        &self.shared.extensions
    }

    /// `MTLCopyAllDevices`: the physical devices in the loader's order. The floor is checked when
    /// one is opened ([`Device::new`](crate::Device::new)), not here.
    pub fn physical_devices(&self) -> Result<Vec<PhysicalDevice>, Error> {
        let instance = &self.shared.instance;
        let handles = whole(PHYSICAL_DEVICES, |count, handles| {
            // SAFETY: the instance is live, and the buffer holds the count's handles.
            unsafe {
                (instance.fp_v1_0().enumerate_physical_devices)(instance.handle(), count, handles)
            }
        })
        .map_err(Error::vulkan("vkEnumeratePhysicalDevices"))?;
        Ok(handles
            .into_iter()
            .map(|raw| PhysicalDevice {
                instance: self.clone(),
                raw,
            })
            .collect())
    }

    /// No Metal counterpart: the loader and the instance, for the consumer's own calls (making a
    /// window surface). The runtime keeps owning both; the consumer destroys neither.
    pub fn raw(&self) -> (&ash::Entry, &ash::Instance) {
        (&self.shared.entry, &self.shared.instance)
    }

    /// No Metal counterpart (a Metal device lives as long as the process): waits up to `timeout`
    /// for every device made from the instance to be torn down, its `VkDevice` destroyed, every
    /// object of it freed and the runtime thread that tore it down joined. True once every one
    /// is, at once where none is pending. False once `timeout` passes first, and at once on a
    /// thread of the runtime (in a handler or a listener), which the wait could need to end.
    ///
    /// A device whose last handle drops on the consumer's thread is torn down in that drop. One
    /// whose last handle drops in a handler or a listener is torn down on the runtime's reaper
    /// once the handler returns, after the drop: the consumer calls this before it drops its last
    /// handle of the instance or ends the process. A device with a handle still out, or an object
    /// made from it still held, is not torn down, and the wait answers false once `timeout`
    /// passes. After a false answer, the device's [`Counters`](crate::Counters), taken before the
    /// drops, tell which: [`Gauges::handles_out`](crate::Gauges::handles_out).
    pub fn wait_until_devices_torn_down(&self, timeout: Duration) -> bool {
        self.shared
            .teardowns
            .wait(Instant::now().checked_add(timeout))
    }

    /// The instance's function table.
    pub(crate) fn vk(&self) -> &ash::Instance {
        &self.shared.instance
    }

    /// Its devices not yet torn down.
    pub(crate) fn teardowns(&self) -> &Arc<Teardowns> {
        &self.shared.teardowns
    }
}

/// The Vulkan loader's standard names on this platform, in the order [`load`] tries them through
/// the system's library search.
const LOADER_NAMES: &[&str] = if cfg!(windows) {
    &["vulkan-1.dll"]
} else if cfg!(target_vendor = "apple") {
    &["libvulkan.dylib", "libvulkan.1.dylib"]
} else {
    &["libvulkan.so.1", "libvulkan.so"]
};

/// The Vulkan loader: the library at `path` where one is given, else the first of
/// [`LOADER_NAMES`] the system's library search finds. Err: the given path's failure, or the
/// first name's where none loads.
///
/// # Safety
///
/// `path`, where given, is a Vulkan loader.
unsafe fn load(path: Option<&Path>) -> Result<ash::Entry, ash::LoadingError> {
    // SAFETY: the library is the caller's loader, or the system's under a loader's standard name;
    // loading a loader runs its initialisation and nothing else.
    let from = |name: &std::ffi::OsStr| unsafe { ash::Entry::load_from(name) };
    match path {
        Some(path) => from(path.as_os_str()),
        None => from(LOADER_NAMES[0].as_ref()).or_else(|first| {
            (LOADER_NAMES[1..].iter())
                .find_map(|name| from(name.as_ref()).ok())
                .ok_or(first)
        }),
    }
}

/// `vkCreateInstance` at the floor's version with the extensions `names`, through `drivers` alone
/// where any is given ([`Instance::with_drivers`]). Where `VK_KHR_portability_enumeration` is among
/// the names, portability devices are listed too.
///
/// # Safety
///
/// `entry` is a loader's, and each of `drivers` a driver's, which stay loaded while the instance
/// lives.
unsafe fn create(
    entry: &ash::Entry,
    names: &[CString],
    drivers: &[vk::PFN_vkGetInstanceProcAddr],
) -> Result<ash::Instance, vk::Result> {
    let pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
    let application = vk::ApplicationInfo::default().api_version(floor::VERSION);
    let portability = ash::khr::portability_enumeration::NAME;
    let flags = match names.iter().any(|name| name.as_c_str() == portability) {
        true => vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR,
        false => vk::InstanceCreateFlags::empty(),
    };
    let infos: Vec<vk::DirectDriverLoadingInfoLUNARG> = (drivers.iter())
        .map(|&driver| {
            vk::DirectDriverLoadingInfoLUNARG::default().pfn_get_instance_proc_addr(Some(driver))
        })
        .collect();
    let mut list = vk::DirectDriverLoadingListLUNARG::default()
        .mode(vk::DirectDriverLoadingModeLUNARG::EXCLUSIVE)
        .drivers(&infos);
    let mut info = vk::InstanceCreateInfo::default()
        .flags(flags)
        .application_info(&application)
        .enabled_extension_names(&pointers);
    if !drivers.is_empty() {
        info = info.push_next(&mut list);
    }
    // SAFETY: `info` and everything it points to live through the call; the loader and each driver
    // are loaded, by the caller.
    unsafe { entry.create_instance(&info, None) }
}

/// The entries of the first buffer the instance extensions are listed into: more than a loader and
/// its drivers list, so the listing is one call.
const EXTENSIONS: usize = 256;
/// The handles of the first buffer the physical devices are listed into.
const PHYSICAL_DEVICES: usize = 16;

/// The names of the instance extensions `entry` lists, through a first buffer of `room` entries
/// ([`whole`]).
///
/// # Safety
///
/// `entry` is a loader's, or a driver's, which stays loaded through the call.
pub(crate) unsafe fn listed(entry: &ash::Entry, room: usize) -> Result<Vec<CString>, Error> {
    let listed: Vec<vk::ExtensionProperties> = whole(room, |count, properties| {
        // SAFETY: the loader is loaded, by the caller, no layer is named, and the buffer holds the
        // count's entries.
        unsafe {
            (entry.fp_v1_0().enumerate_instance_extension_properties)(
                std::ptr::null(),
                count,
                properties,
            )
        }
    })
    .map_err(Error::vulkan("vkEnumerateInstanceExtensionProperties"))?;
    Ok((listed.iter())
        .filter_map(|properties| properties.extension_name_as_c_str().ok())
        .map(CStr::to_owned)
        .collect())
}

/// The whole list `list` writes, a Vulkan enumeration given a buffer's count and its entries: one
/// call where a buffer of `room` entries holds it, and another with twice the room after each that
/// answers `VK_INCOMPLETE`. The count is not asked first, as that is a call of its own, and the
/// loader goes through every installed driver at each: a listing of the instance extensions takes
/// about a second where NVIDIA's driver is installed without its card.
fn whole<T: Clone + Default>(
    room: usize,
    mut list: impl FnMut(&mut u32, *mut T) -> vk::Result,
) -> Result<Vec<T>, vk::Result> {
    let mut entries = vec![T::default(); room];
    loop {
        let mut count = entries.len() as u32;
        match list(&mut count, entries.as_mut_ptr()) {
            vk::Result::SUCCESS => {
                entries.truncate(count as usize);
                return Ok(entries);
            }
            vk::Result::INCOMPLETE => entries.resize(2 * entries.len(), T::default()),
            error => return Err(error),
        }
    }
}

/// The instance extensions instance creation enables: the floor's, then each of the optional
/// ones' and of `extensions` that is offered, once each, and where the consumer gives drivers
/// (`direct`), direct driver loading, which only the loader offers. Without drivers, an extension
/// is offered where the `loader` lists it. With them (`drivers`, the names they list), the loader
/// loads no driver its manifests name, though its list holds their extensions too: there an
/// extension is offered where a given driver lists it, or, for the optional ones, which the loader
/// implements itself (`VK_KHR_portability_enumeration`), where the loader lists it. Err:
/// [`Error::NoDirectDriverLoading`] where `direct` and the loader does not list it.
pub(crate) fn enabled(
    loader: &[CString],
    drivers: &[CString],
    extensions: &[&CStr],
    direct: bool,
) -> Result<Vec<CString>, Error> {
    let lists =
        |list: &[CString], name: &CStr| list.iter().any(|offered| offered.as_c_str() == name);
    let mut names = each_once(extensions, |name, in_the_loader| {
        lists(drivers, name) || ((!direct || in_the_loader) && lists(loader, name))
    });
    if direct {
        let direct = ash::lunarg::direct_driver_loading::NAME;
        if !loader.iter().any(|offered| offered.as_c_str() == direct) {
            return Err(Error::NoDirectDriverLoading);
        }
        if !names.iter().any(|enabled| enabled.as_c_str() == direct) {
            names.push(direct.to_owned());
        }
    }
    Ok(names)
}

/// The floor's instance extensions, then each of the optional ones and of `extensions` that `offered`
/// says yes to, given its name and whether the loader implements it itself (the optional ones), once
/// each.
fn each_once(extensions: &[&CStr], offered: impl Fn(&CStr, bool) -> bool) -> Vec<CString> {
    let mut names: Vec<CString> = (floor::INSTANCE_EXTENSIONS.iter())
        .map(|&name| name.to_owned())
        .collect();
    let optional = (floor::OPTIONAL_INSTANCE_EXTENSIONS.iter()).map(|&name| (name, true));
    let asked = extensions.iter().map(|&name| (name, false));
    for (name, in_the_loader) in optional.chain(asked) {
        if offered(name, in_the_loader) && !names.iter().any(|named| named.as_c_str() == name) {
            names.push(name.to_owned());
        }
    }
    names
}

impl Drop for Shared {
    fn drop(&mut self) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let park = crate::device::lock(&self.park_destroy).take();
            if let Some(park) = park {
                park.wait();
                park.wait();
            }
        }
        let _loading = lock(&LOADING);
        // SAFETY: every physical device and device made from the instance holds a clone of it, so
        // none is alive; the consumer's own objects are gone by its contract.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// No Metal counterpart: one entry of `MTLCopyAllDevices` before it is opened, a physical device
/// of one [`Instance`]. [`Device::new`](crate::Device::new) opens it; holding it keeps the instance
/// alive.
#[derive(Clone)]
pub struct PhysicalDevice {
    instance: Instance,
    raw: vk::PhysicalDevice,
}

impl PhysicalDevice {
    /// No Metal counterpart: the Vulkan handle, for the consumer's own queries (its name, its
    /// surface support).
    pub fn raw(&self) -> vk::PhysicalDevice {
        self.raw
    }

    /// No Metal counterpart (every Metal device runs every program its family supports): checks
    /// the device against the runtime's floor. Returns what it offers above the floor, or every
    /// item of the floor it lacks; for memory it checks only that a type with each set of flags
    /// exists, and [`Device::new`](crate::Device::new) finishes the check on the created device.
    pub fn check(&self) -> Result<floor::Capabilities, floor::BelowFloor> {
        let (entry, instance) = self.instance.raw();
        // SAFETY: the instance listed the device, and was created at the floor's version.
        unsafe { floor::check(entry, instance, self.raw) }
    }

    /// What the runtime reads from the device, as of one that lists none of `without`:
    /// [`Device::new`](crate::Device::new) checks it against the floor and makes the device from it.
    pub(crate) fn query(&self, without: &[&CStr]) -> floor::Queried {
        let (entry, instance) = self.instance.raw();
        // SAFETY: as `check`.
        unsafe { floor::query(entry, instance, self.raw, without) }
    }

    /// The instance that listed it.
    pub(crate) fn instance(&self) -> &Instance {
        &self.instance
    }
}
