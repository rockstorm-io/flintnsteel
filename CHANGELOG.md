# 0.2.1

Major bug fixes and internal improvements

# 0.2.0

Fix typos in documentation

Add `flintnsteel_derive` crate and `CloneIn` derive macro

Add `Arena::alloc_slice_padded` and `Arena::alloc_slice_padded_with_rc` methods

Add `CloneIn` implementations for tuples

Remove CloneIn auto-implementation for Clone types

Fix UB in `Vec::dealloc` and use-after-free when dropping values contructed by `Box::from_mut` method

Add `Box::dealloc` method

Specify 'a lifetime for `Box` deref implementations

Improve documentation

# 0.1.2

Patch documentation

# 0.1.1

Fix failed doc builds