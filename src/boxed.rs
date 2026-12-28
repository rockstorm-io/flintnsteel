use core::ptr::{NonNull, drop_in_place, slice_from_raw_parts_mut};
use core::borrow::{Borrow, BorrowMut};
use core::ops::{Deref, DerefMut};
use core::fmt::{Debug, Display};
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::cell::RefCell;
use core::cmp::Ordering;
use core::alloc::Layout;
use core::mem::forget;

use crate::Arena;

/// A trait that allows explicit creation of duplicate value inside an [`Arena`].
///
/// Implementations are not obligatory to return pointers to the values. Container types
/// will usually clone values bound to the allocator lifetime and return stack-allocated `Self`.
///
/// Additionally, `CloneIn` trait implementation can be the same as `Clone`, which is
/// the case for all integer types.
///
/// # Example
///
/// ```
/// use flintnsteel::Arena;
/// use flintnsteel::boxed::CloneIn;
///
/// let arena = Arena::new();
/// let boxed = arena.alloc_slice_with_boxed(|_| 5, 5);
///
/// assert_eq!(*boxed, [5, 5, 5, 5, 5]);
///
/// let cloned = boxed.clone_in(&arena);
///
/// assert_eq!(*cloned, [5, 5, 5, 5, 5]);
/// ```
///
/// If `derive` feature present, the crate exports `CloneIn` derive macro from `flintnsteel_derive`,
/// which is usually the pick for container types implementations:
///
/// ```
/// use flintnsteel::boxed::{Box, CloneIn};
/// use flintnsteel::{CloneIn, Arena};
///
/// #[derive(CloneIn)]
/// struct Car<'a> {
///     model: Box<'a, str>,
///     series: u64,
/// }
///
/// let arena = Arena::new();
/// let car = Car { model: arena.alloc_str_copied_boxed("Vapid"), series: 2 };
///
/// // The cloned value is placed at the stack
/// let cloned = car.clone_in(&arena);
///
/// assert_eq!(&cloned.model, &car.model);
/// assert_eq!(&cloned.series, &car.series);
/// ```
///
/// To clone mutable or arena-allocated type, use [`Box`] to wrap the value.
///
/// The example above uses the same approach because for a direct `&mut` allocation derive macro
/// would generate call to `&mut str`, which does not have `CloneIn` implementation.
///
/// ```
/// use flintnsteel::boxed::{Box, CloneIn};
/// use flintnsteel::{Arena, CloneIn};
///
/// #[derive(CloneIn)]
/// struct StackArray(#[clone] [u8; 256]);
///
/// let arena = Arena::new();
/// let value = arena.alloc_boxed(StackArray([0; 256]));
///
/// assert_eq!(
///     &value.clone_in(&arena).0,
///     &value.0
/// );
/// ```
///
/// [`Clone`]: core::clone::Clone
/// [`Box`]: crate::boxed::Box
pub trait CloneIn<'a> {
    /// Cloned value type.
    ///
    /// Must be `Self` with `'a` allocator lifetime. Arena-allocated types (`&str`, `&[T]`)
    /// return `&'a mut`
    type Cloned: 'a;

    /// Allocate a span of memory inside `arena` and copy a duplicate of `self` into it.
    ///
    /// # Example
    ///
    /// ```
    /// use flintnsteel::Arena;
    /// use flintnsteel::boxed::CloneIn;
    ///
    /// let arena = Arena::new();
    /// let str = arena.alloc_str_copied("C'mon");
    ///
    /// let _ = (&*str).clone_in(&arena);
    /// ```
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned;
}

impl<'a, T> CloneIn<'a> for &[T]
where
    T: CloneIn<'a>,
{
    type Cloned = &'a mut [T::Cloned];

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        arena.alloc_slice_with(|i| self[i].clone_in(arena), self.len())
    }
}

impl<'a> CloneIn<'a> for &str {
    type Cloned = &'a mut str;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        arena.alloc_str_copied(self)
    }
}

impl<'a, T> CloneIn<'a> for Option<T>
where
    T: CloneIn<'a>,
{
    type Cloned = Option<T::Cloned>;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        self.as_ref().map(|v| v.clone_in(arena))
    }
}

impl<'a, T, E> CloneIn<'a> for Result<T, E>
where
    T: CloneIn<'a>,
    E: CloneIn<'a>,
{
    type Cloned = Result<T::Cloned, E::Cloned>;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        match self {
            Ok(v) => Ok(v.clone_in(arena)),
            Err(e) => Err(e.clone_in(arena)),
        }
    }
}

impl<'a, T> CloneIn<'a> for RefCell<T>
where
    T: CloneIn<'a>,
{
    type Cloned = RefCell<T::Cloned>;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        RefCell::new(self.borrow().clone_in(arena))
    }
}

macro_rules! copy_clone_in {
    ($($ty:ty),*) => {
        $(
            impl<'a> CloneIn<'a> for $ty {
                type Cloned = Self;

                #[inline(always)]
                fn clone_in(&self, _arena: &'a Arena) -> Self::Cloned {
                    *self
                }
            }
        )*
    };
}

copy_clone_in!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, f32, f64, usize, bool, char);

macro_rules! tuple_clone_in {
    ($(($($ty:ident $idx:tt),+))*) => {
        $(
            impl<'a, $($ty: CloneIn<'a>),+> CloneIn<'a> for ($($ty,)+) {
                type Cloned = ($($ty::Cloned,)+);

                fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
                    ($(self.$idx.clone_in(arena),)+)
                }
            }
        )*
    }
}

tuple_clone_in! {
    (A 0)
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, D 3)
    (A 0, B 1, C 2, D 3, E 4)
    (A 0, B 1, C 2, D 3, E 4, F 5)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8)
}

/// A wrapper on top of some arena allocation, providing [`Drop`] implementation.
///
/// That's all! Box owns its allocation, calls drop on its value. Unboxing a box will turn it back
/// to a reference to the allocation. Wrapping `&mut T` will allow calling [`CloneIn`] via deref to `&T`.
///
/// # Examples
///
/// ```rust,no_run
/// use flintnsteel::Arena;
/// use std::io::Write;
/// use std::fs::File;
///
/// let arena = Arena::new();
/// let mut file = arena.alloc_boxed(File::open("tinyme.txt").unwrap());
///
/// file.write_all("Drops™".as_bytes()).unwrap();
/// ```
///
/// Box carries `'a` lifetime bound to the allocation, so we need to drop it
/// before if we want to reset the arena:
///
/// ```
/// use flintnsteel::Arena;
///
/// let mut arena = Arena::new();
/// let boxed = arena.alloc_str_copied_boxed("Waiting for the allocator_api to become stabilized");
///
/// drop(boxed);
/// arena.reset();
/// ```
///
/// [`Box::pin`]: crate::boxed::Box::pin
/// [`Box`]: crate::boxed::Box
pub struct Box<'a, T: ?Sized> {
    ptr: NonNull<T>,
    _marker: PhantomData<(&'a (), T)>,
}

impl<'a, T: ?Sized> Box<'a, T> {
    /// Deconstructs this [`Box`] into pointer to the allocation.
    ///
    /// # Example
    ///
    /// ```
    /// use flintnsteel::Arena;
    ///
    /// let arena = Arena::new();
    /// let boxed = arena.alloc_boxed(0);
    ///
    /// let ptr = boxed.into_raw();
    /// assert_eq!(unsafe { ptr.read() }, 0);
    /// ```
    #[inline]
    pub const fn into_raw(self) -> NonNull<T> {
        let ptr = self.ptr;
        forget(self);

        ptr
    }

    /// Constructs a new [`Box`] from `ptr` pointing to an allocation.
    ///
    /// The value will be dropped when box is dropped. If the pointer within range
    /// of an arena allocator, calling [`Box::dealloc_in`] will free the memory.
    ///
    /// # Safety
    ///
    /// - `ptr` must be valid `T`.
    ///
    /// - allocation `ptr` points to must outlive newly constructed [`Box`]
    #[inline]
    pub const unsafe fn from_raw(ptr: NonNull<T>) -> Self {
        Self {
            ptr,
            _marker: PhantomData,
        }
    }

    /// Takes ownership of the value behind a mutable reference.
    ///
    /// # Safety
    ///
    /// - after this method called, the reference must not be reborrowed and the value
    ///   must be accessed only though [`Box`].
    ///
    /// This applies even for outliving value, because [`Box::dealloc_in`] can free the memory
    /// or the value might get dropped when the lifetime ends
    #[inline]
    pub const unsafe fn from_mut(reference: &'a mut T) -> Self {
        unsafe {
            // Safety: the reference we got is guaranteed by the borrow checker to be unique,
            // therefore we can safely create a `Box` from it and the `'a` lifetime will
            // prevent any coexisting borrows.
            // The value won't be dropped because const assert enforces that
            Self::from_raw(NonNull::from_mut(reference))
        }
    }

    /// Unbox the value of this [`Box`], consuming it.
    ///
    /// Creating boxed allocation and unboxing it is basically the same as
    /// allocating a reference.
    ///
    /// # Example
    ///
    /// ```
    /// use flintnsteel::Arena;
    ///
    /// let arena = Arena::new();
    /// let boxed = arena.alloc_boxed(0);
    ///
    /// let unboxed = boxed.unbox();
    ///
    /// assert_eq!(*unboxed, 0);
    /// ```
    #[inline]
    pub const fn unbox(self) -> &'a mut T {
        let mut ptr = self.ptr;
        forget(self);

        unsafe {
            // Safety: we consume self, so no other mutable reference can
            // exist at this moment. `ptr` is never dangling
            ptr.as_mut()
        }
    }

    /// Drops this [`Box`] and deallocates its memory inside `arena`.
    ///
    /// If the allocation is not the last in `arena` or the arena isn't the one
    /// where the allocation lives, this will have no effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use flintnsteel::Arena;
    ///
    /// let arena = Arena::new();
    /// let boxed = arena.alloc_boxed(0);
    ///
    /// boxed.dealloc_in(&arena);
    /// ```
    ///
    /// An example where calling [`Box::dealloc_in`] will have no effect:
    ///
    /// ```
    /// use flintnsteel::Arena;
    ///
    /// let arena = Arena::new();
    /// let boxed = arena.alloc_boxed(0);
    ///
    /// // This has no effect because the allocation is stored inside other arena
    /// boxed.dealloc_in(&Arena::new());
    /// ```
    #[inline]
    pub fn dealloc_in(self, arena: &Arena) {
        let ptr = self.ptr.cast::<u8>();
        let layout = Layout::for_value(&*self);

        drop(self);

        unsafe {
            // Safety: this is safe because `Arena::dealloc` checks the pointer
            // to be the last in the arena. Our pointer and the cursor pointer
            // of the arena's chunk are unique, so if `arena` is not the actual
            // origin of this `Box`, the check will simply return early
            arena.dealloc(ptr, layout);
        }
    }

    /// Returns a `*const` pointer to the value
    #[inline]
    pub const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns `*mut` pointer to the value
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

impl<'a, T> Box<'a, MaybeUninit<T>> {
    /// Converts [`Box<MaybeUninit<T>>`] to [`Box<T>`].
    ///
    /// # Safety
    ///
    /// The value must be in initialized state, i.e. it must be a valid `T`
    #[inline]
    pub unsafe fn assume_init(self) -> Box<'a, T> {
        let ptr = self.into_raw();
        unsafe {
            // Safety: caller guarantees value to be initialized and `MaybeUninit<T>`
            // has the same layout as `T`
            Box::from_raw(ptr.cast::<T>())
        }
    }
}

impl<'a, T> Box<'a, [MaybeUninit<T>]> {
    /// Converts [`Box<[MaybeUninit<T>]>`] to [`Box<[T]>`].
    ///
    /// # Safety
    ///
    /// All values of array stored inside this [`Box`] must be initialized, i.e. valid `T`
    #[inline]
    pub unsafe fn assume_init(self) -> Box<'a, [T]> {
        let ptr = self.into_raw();
        let new_ptr = slice_from_raw_parts_mut(ptr.as_ptr().cast::<T>(), ptr.len());
        unsafe {
            // Safety: caller guarantees all values to be initialized, `MaybeUninit<T>` has the same
            // layout as `T`, `ptr` was derived from `NonNull`
            Box::from_raw(NonNull::new_unchecked(new_ptr))
        }
    }
}

impl<'a, T: ?Sized + 'a> Deref for Box<'a, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { self.ptr.as_ref() }
    }
}

impl<'a, T: ?Sized + 'a> DerefMut for Box<'a, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { self.ptr.as_mut() }
    }
}

impl<'a, T: ?Sized + 'a> AsRef<T> for Box<'a, T> {
    #[inline]
    fn as_ref(&self) -> &T {
        unsafe { self.ptr.as_ref() }
    }
}

impl<'a, T: ?Sized + 'a> AsMut<T> for Box<'a, T> {
    #[inline]
    fn as_mut(&mut self) -> &mut T {
        unsafe { self.ptr.as_mut() }
    }
}

impl<'a, T: ?Sized + 'a> Borrow<T> for Box<'a, T> {
    #[inline]
    fn borrow(&self) -> &T {
        unsafe { self.ptr.as_ref() }
    }
}

impl<'a, T: ?Sized + 'a> BorrowMut<T> for Box<'a, T> {
    #[inline]
    fn borrow_mut(&mut self) -> &mut T {
        unsafe { self.ptr.as_mut() }
    }
}

impl<'a, T> From<Box<'a, [T]>> for &'a mut [T] {
    #[inline]
    fn from(value: Box<'a, [T]>) -> Self {
        value.unbox()
    }
}

impl<'a> From<Box<'a, str>> for &'a mut str {
    #[inline]
    fn from(value: Box<'a, str>) -> Self {
        value.unbox()
    }
}

impl<T: ?Sized + Display> Display for Box<'_, T> {
    #[inline]
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.deref().fmt(f)
    }
}

impl<T: ?Sized + Debug> Debug for Box<'_, T> {
    #[inline]
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.deref().fmt(f)
    }
}

impl<'a, T> CloneIn<'a> for Box<'_, T>
where
    T: CloneIn<'a> + ?Sized,
{
    type Cloned = Box<'a, T::Cloned>;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        arena.alloc_boxed((**self).clone_in(arena))
    }
}

impl<'a, T> CloneIn<'a> for Box<'_, [T]>
where
    T: CloneIn<'a>,
{
    type Cloned = Box<'a, [T::Cloned]>;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        arena.alloc_slice_with_boxed(|i| self[i].clone_in(arena), self.len())
    }
}

impl<'a> CloneIn<'a> for Box<'_, str> {
    type Cloned = Box<'a, str>;

    #[inline]
    fn clone_in(&self, arena: &'a Arena) -> Self::Cloned {
        arena.alloc_str_copied_boxed(self)
    }
}

impl<T: ?Sized + Hash> Hash for Box<'_, T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl<T: ?Sized + PartialEq> PartialEq for Box<'_, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: ?Sized + Eq> Eq for Box<'_, T> {}

impl<T: ?Sized + PartialOrd> PartialOrd for Box<'_, T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        PartialOrd::partial_cmp(&**self, other)
    }
}

impl<'a, T: ?Sized> Drop for Box<'a, T> {
    #[inline]
    fn drop(&mut self) {
        unsafe {
            // Safety: `ptr` is never dangling and safe access to the `ptr` is
            // impossible because we're in a drop method
            drop_in_place(self.ptr.as_ptr());
        }
    }
}
