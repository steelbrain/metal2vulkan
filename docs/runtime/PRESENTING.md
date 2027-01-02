# Presenting

The consumer presents on the runtime's own device, in its process: it owns the surface, the
swapchain, the acquires, the presents, their pacing and the window's recovery, and the runtime
renders into the swapchain's images. Nothing is exported, imported or copied.

- `Device::new_drawable_texture` (unsafe) is the texture a `CAMetalDrawable` answers, over one of
  the swapchain's images, which the runtime never destroys. The consumer gives the swapchain's
  create info and a texture descriptor: a 2D texture of one level of the swapchain's image extent
  (else `Refusal::DrawableDescriptor`, as for a swapchain of more than one array layer), of a pixel
  format the runtime holds in the swapchain's image format (`Refusal::DrawableFormat`;
  `BGRA8Unorm` in `B8G8R8A8_UNORM`), and of a usage whose image usage the swapchain's images have:
  transfer source and destination always, as the CPU and blits reach any Metal texture, and
  sampled, storage and colour attachment for shader-read, shader-write and render-target usage
  (`Refusal::DrawableUsage`, naming what they lack). Its home layout, views, elements of set 1 at
  its index and hazards are a texture's of its usage. That the image is the swapchain's is the
  call's safety contract: the runtime cannot check it.
- `Texture::drawable_acquired` (unsafe) is the runtime's part of `nextDrawable`, called once the
  consumer has acquired the image with a fence (`vkAcquireNextImageKHR`) and waited for the fence.
  The image moves to its home layout in the upload of the next commit, ahead of every command buffer
  committed after the call, as a new texture's does: from undefined the first time, and from the
  present layout after a present, which keeps its texels as Vulkan keeps a presented image's. A
  second acquire before a present is `Refusal::DrawableAcquired`.
- `CommandBuffer::acquire_drawable` (unsafe) is the GPU-waited form of `vkAcquireNextImageKHR`
  with a binary semaphore. It marks the drawable acquired, waits on `wait` at
  `COLOR_ATTACHMENT_OUTPUT | TRANSFER` in the current segment's own `VkSubmitInfo2` (earlier
  segments do not stall on it), and moves the image home inside that segment
  (`Metrics::other_barriers`, same undefined or present-layout rules as
  `Texture::drawable_acquired`). Commit this command buffer ahead of dependent uses or presents
  (host copies do not wait for it); dropping it uncommitted restores the prior turn. Refusals:
  `Refusal::DrawableSemaphoreRepeated`, `Refusal::DrawableAcquired`, `Refusal::NotDrawable`.
- `CommandBuffer::binary_wait_submitted(wait)` reports per semaphore whether `wait`'s segment was
  submitted by a succeeding `vkQueueSubmit2` (including an empty `OutOfMemory` withdrawal retry).
  Read after `wait_until_completed`: `true` proves submission (still await GPU completion before
  reusing or destroying `wait`); `false` means no succeeding `vkQueueSubmit2` took `wait` (neither
  a completed WSI signal nor `vkDeviceWaitIdle` unsignals it, and a genuine `VK_ERROR_DEVICE_LOST`
  from `vkQueueSubmit2` leaves `wait` potentially in use until `vkDeviceWaitIdle` or teardown).
- `CommandBuffer::present_drawable` (unsafe) is the runtime's part of `presentDrawable:`: once
  every command of the command buffer has run, wherever it was encoded, the image is in the present
  layout, moved in the last segment's end barrier, and the consumer's binary semaphore is
  signalled, in that segment's submit info beside the progress semaphore. The group with it goes
  to the driver at once. The command buffer is scheduled once that submission has passed
  `vkQueueSubmit2`: its status, its kernel times, its scheduled handlers and `wait_until_scheduled`
  all follow the call, so a present made from then waits on a signal already submitted, as Vulkan
  requires. A present from the command buffer's own scheduled handler is valid; one that blocks holds
  back the queue's later handlers, as any handler does, and no submission. The drawable is presented at the commit, the presentation engine's
  until the next acquire. A command buffer may present several drawables, each with a semaphore of
  its own; the same semaphore twice is `Refusal::DrawableSemaphoreRepeated`. A present of a
  drawable not acquired since its last present, or that a command buffer (this one too) already
  presents, is `Refusal::DrawableNotAcquired`; of a texture not over a swapchain's image,
  `Refusal::NotDrawable`. A command buffer dropped uncommitted leaves its drawable acquired. That
  the semaphore is unsignalled with no signal or wait pending is the call's safety contract.
- The presenting queue is the runtime's own, the device's one queue, on every device:
  `Device::with_present_queue` runs the consumer's call with it under the lock every submission of
  the runtime takes. The runtime makes one `VkQueue` and submits and presents on it on every device
  because presenting on a second queue of the same family lost the device within seconds on GTX
  10-series cards under NVIDIA's Windows drivers 581 and 582, as a user reported, and the one-queue
  form was confirmed to fix it on a GTX 1070 Max-Q; its cost is the wait for the queue's lock in
  "Known gaps of presenting". The consumer's presents and the runtime's submissions never reach the
  queue at once, and the runtime's submissions wait while the call runs, a wait counted in
  `Metrics::queue_lock_wait_nanos`; a present that blocks holds them while it blocks. Inside the
  call the consumer waits for nothing that needs a thread of the runtime's or the lock, such as a
  command buffer committed and not yet scheduled. A wait for work already submitted to the queue
  ends, `vkQueueWaitIdle` included: no batch the runtime submits waits on a signal that only a later
  submission gives.
- The consumer's order: one drawable texture per swapchain image; each frame either acquire with a
  fence, wait and call `drawable_acquired`, or acquire with a binary semaphore and call
  `CommandBuffer::acquire_drawable` on the frame's command buffer (committed ahead of any dependent
  submission); then encode into the texture, call `present_drawable` with the ready semaphore,
  `commit`, `wait_until_scheduled`, and where the status is not `Error`, call `vkQueuePresentKHR`
  waiting on the ready semaphore inside `with_present_queue`. On `Error` on the binary-semaphore
  path, wait for completion and check `CommandBuffer::binary_wait_submitted` per acquire semaphore.
  Encoders may also be recorded into the texture before `drawable_acquired`, with other command
  buffers committed in between: the call then comes before `present_drawable` and before the commit
  of every command buffer that uses the texture. The runtime does not check that order, and a
  command buffer committed ahead of the call runs on an image that is not in its home layout. A CPU
  copy (`Texture::replace_region`, `Texture::get_bytes`) is not recorded, and follows the acquire.

## Destroying a swapchain

`vkDestroySwapchainKHR` needs every use of the swapchain's images complete. The runtime uses an
image in the command buffers that encode into, acquire (`CommandBuffer::acquire_drawable`) or
present its drawable, and in the move home each `Texture::drawable_acquired` queues for the
runtime's submission of the next commit. Before the consumer destroys a swapchain:

1. Every command buffer that encoded into, acquired or presented one of its drawables has completed
   (`wait_until_completed` has returned for it), and so has each of the consumer's presents.
2. A drawable acquired with `Texture::drawable_acquired` since the commit of the last command
   buffer that presented it (one whose presenting command buffer was dropped uncommitted): a
   command buffer with commands committed after the acquire has completed. Its submission, or an
   earlier one, carried the move home. (For `CommandBuffer::acquire_drawable`, the move home lives
   in that command buffer itself, so dropping it uncommitted queues nothing and step 1 covers a
   committed one.)
3. The drawables' textures over its images are dropped: the runtime records nothing more for
   their images. Their views go once the runtime frees them, which may be after the swapchain:
   Vulkan lets a view outlive its image, as a view's parent is the device.

## Known gaps of presenting

- `Texture::drawable_acquired` waits on a CPU fence first; `CommandBuffer::acquire_drawable` waits
  on the GPU in its segment's submit info, so earlier segments do not stall while later segments
  merged into that submit info share the wait.
- A presenting command buffer that ends without running (`NotRun`, `DeviceLost`) before its
  submission, or that its submission withdrew for want of memory (`OutOfMemory`), is never
  scheduled and signals nothing: its status goes to `Error`, its scheduled handlers run as it
  retires, and the image stays acquired, possibly not in the present layout. The consumer presents
  nothing and makes its swapchain again (checking `CommandBuffer::binary_wait_submitted` on the
  binary-semaphore path).
- The runtime's submissions wait for the queue's lock while a present holds it
  (`Device::with_present_queue`), a wait counted in `Metrics::queue_lock_wait_nanos`; a present
  that blocks in the driver holds them for as long as it blocks. Measured under a macOS guest on
  NVIDIA's Linux driver (620.70.06, Linux 7.3), against presenting on a queue of its own: in a 3D
  benchmark that presents every frame, 0.054 against 0.042 ms of waits a second on an RTX 2080 and
  0.152 against 0.074 on an RTX 3090, the longest single wait 1.0 ms; while dragging windows on the
  desktop, up to 0.52 ms a second on the RTX 3090 with single waits of 7.2 and 12.3 ms, and one of
  33.3 ms in a cold run on the RTX 2080, each in the interval that held the longest present call.
  None showed as a missed frame: the frame rate and the 99th-percentile frame gap were the same or
  better on both cards.
