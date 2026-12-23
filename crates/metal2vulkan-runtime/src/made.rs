//! A value the first caller that needs it makes, while every other waits for that make.
//!
//! What the runtime makes at a first need and keeps for its owner's life: a content's
//! `VkPipeline`s and variants, a state's twins, a texture's views, elements and images made at the
//! first draw that reads through them, set 2. Each is a [`Made`] in its owner. Where what is made
//! is one of many under a key (the variants of a kernel, the contents of the device's map) or is
//! made ahead by the block-maker thread, the list or the pool has a wait of its own.

use crate::device::lock;
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};

#[cfg(test)]
thread_local! {
    /// Told each time a call on this thread begins to wait for another thread's make in flight, for
    /// a test that ends that make once a call waits for it.
    pub(crate) static WAITING: std::cell::RefCell<Option<std::sync::mpsc::Sender<()>>> =
        const { std::cell::RefCell::new(None) };
}

/// A value made once, by one thread at a time. A make that failed or panicked keeps nothing: a
/// caller that waited for it, or the next one, makes the value again. Once made it is read with no
/// lock.
pub(crate) struct Made<T> {
    made: OnceLock<T>,
    /// Held while a thread makes the value.
    making: Mutex<()>,
}

impl<T> Default for Made<T> {
    fn default() -> Made<T> {
        Made {
            made: OnceLock::new(),
            making: Mutex::new(()),
        }
    }
}

/// The value, made already.
impl<T> From<T> for Made<T> {
    fn from(value: T) -> Made<T> {
        Made {
            made: value.into(),
            making: Mutex::new(()),
        }
    }
}

impl<T> Made<T> {
    /// The value, where it is made.
    pub(crate) fn get(&self) -> Option<&T> {
        self.made.get()
    }

    /// The value: waited for where another thread is making it, and made with `make` on the calling
    /// thread where none is or that make failed.
    ///
    /// Err: `make`'s.
    pub(crate) fn ensure<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        if let Some(value) = self.get() {
            return Ok(value);
        }
        let _making = self.tried().unwrap_or_else(|| {
            #[cfg(test)]
            WAITING.with_borrow(|told| {
                if let Some(told) = told {
                    // A test that stopped listening is told nothing.
                    let _ = told.send(());
                }
            });
            lock(&self.making)
        });
        // Another thread may have made it since.
        match self.get() {
            Some(value) => Ok(value),
            None => self.made_by(make),
        }
    }

    /// Makes the value with `make` on the calling thread ahead of its need: `None` where it is made
    /// or being made, which waits for nothing.
    ///
    /// Err: `make`'s.
    pub(crate) fn ahead<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<Option<&T>, E> {
        if self.get().is_some() {
            return Ok(None);
        }
        let Some(_making) = self.tried() else {
            return Ok(None);
        };
        match self.get() {
            Some(_) => Ok(None),
            None => self.made_by(make).map(Some),
        }
    }

    /// The value, taken from its owner as that goes.
    pub(crate) fn take(&mut self) -> Option<T> {
        self.made.take()
    }

    /// The value, for its owner as that goes.
    pub(crate) fn get_mut(&mut self) -> Option<&mut T> {
        self.made.get_mut()
    }

    /// The hold a thread makes the value under, `None` where another has it. One a panic left is as
    /// good: it guards nothing.
    fn tried(&self) -> Option<MutexGuard<'_, ()>> {
        match self.making.try_lock() {
            Ok(held) => Some(held),
            Err(TryLockError::Poisoned(held)) => Some(held.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Keeps what `make` gives, under the hold of a caller that found nothing made.
    fn made_by<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        let value = make()?;
        Ok(self.made.get_or_init(|| value))
    }
}
