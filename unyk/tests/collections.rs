//! Model comparisons and ownership cleanup for feature-selected collections.
#![cfg(any(
    feature = "fixed-vec",
    feature = "rolling-buffer",
    feature = "slab-array",
    feature = "slab-pool"
))]
use std::{cell::Cell, rc::Rc};
#[derive(Debug)]
struct Tracked(Rc<Cell<usize>>);
impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[cfg(feature = "fixed-vec")]
mod fixed {
    use super::*;
    use unyk::collections::FixedVec;
    #[test]
    fn state_machine_matches_vec_and_failed_push_returns_ownership() {
        let mut actual = FixedVec::<i32, 8>::new();
        let mut expected = Vec::new();
        let mut seed = 1u32;
        for i in 0..2000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match seed % 5 {
                0 => {
                    let result = actual.try_push(i);
                    if expected.len() < 8 {
                        expected.push(i);
                        assert!(result.is_ok());
                    } else {
                        assert_eq!(result, Err(i));
                    }
                }
                1 => assert_eq!(actual.pop(), expected.pop()),
                2 if !expected.is_empty() => {
                    let index = seed as usize % expected.len();
                    assert_eq!(actual.shift_remove(index), expected.remove(index));
                }
                3 if !expected.is_empty() => {
                    let index = seed as usize % expected.len();
                    assert_eq!(actual.swap_remove(index), expected.swap_remove(index));
                }
                _ => {
                    let len = seed as usize % 10;
                    actual.truncate(len);
                    expected.truncate(len);
                }
            }
            assert_eq!(actual.as_slice(), expected);
        }
        let mut zero = FixedVec::<Tracked, 0>::new();
        let count = Rc::new(Cell::new(0));
        let value = zero.try_push(Tracked(count.clone())).unwrap_err();
        assert_eq!(count.get(), 0);
        drop(value);
        assert_eq!(count.get(), 1);
    }
    #[test]
    fn mixed_direction_consumption_drops_each_element_once() {
        let count = Rc::new(Cell::new(0));
        let mut values = FixedVec::<Tracked, 5>::new();
        for _ in 0..5 {
            values.push(Tracked(count.clone()));
        }
        let mut iter = values.into_iter();
        drop(iter.next());
        drop(iter.next_back());
        assert_eq!(iter.len(), 3);
        assert_eq!(count.get(), 2);
        drop(iter);
        assert_eq!(count.get(), 5);
    }
    #[test]
    fn clone_panic_keeps_the_initialized_prefix_valid() {
        #[derive(Debug)]
        struct Bomb {
            clones: Rc<Cell<usize>>,
            drops: Rc<Cell<usize>>,
        }
        impl Clone for Bomb {
            fn clone(&self) -> Self {
                let n = self.clones.get() + 1;
                self.clones.set(n);
                assert_ne!(n, 3, "injected clone failure");
                Self {
                    clones: self.clones.clone(),
                    drops: self.drops.clone(),
                }
            }
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }
        let clones = Rc::new(Cell::new(0));
        let drops = Rc::new(Cell::new(0));
        let source = std::array::from_fn::<_, 4, _>(|_| Bomb {
            clones: clones.clone(),
            drops: drops.clone(),
        });
        let mut values = FixedVec::<Bomb, 8>::new();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || values.extend_from_slice(&source)
            ))
            .is_err()
        );
        // Two successful clones remain owned either by the valid vector prefix or its unwind guard.
        drop(values);
        assert_eq!(drops.get(), 2);
        drop(source);
        assert_eq!(drops.get(), 6);
    }
    #[test]
    fn zero_sized_values_and_capacity_failure() {
        let mut values = FixedVec::<(), 3>::new();
        values.extend_from_slice(&[(); 3]);
        assert!(values.try_extend_from_slice(&[()]).is_err());
        assert_eq!(values.len(), 3);
        assert_eq!(values.into_iter().count(), 3);
    }
}
#[cfg(feature = "rolling-buffer")]
#[test]
fn ring_wraparound_matches_a_bounded_queue() {
    use unyk::collections::RollingBuffer;
    let mut ring = RollingBuffer::<i32, 3>::new();
    let mut expected = std::collections::VecDeque::new();
    for value in 0..100 {
        ring.append(value);
        expected.push_back(value);
        if expected.len() > 3 {
            expected.pop_front();
        }
        assert!(ring.lookback(0).is_none());
        for steps in 1..=4 {
            assert_eq!(ring.lookback(steps), expected.iter().rev().nth(steps - 1));
        }
    }
    *ring.lookback_mut(1).unwrap() = -1;
    assert_eq!(ring.lookback(1), Some(&-1));
    let count = Rc::new(Cell::new(0));
    let mut tracked = RollingBuffer::<Tracked, 2>::new();
    for _ in 0..5 {
        tracked.append(Tracked(count.clone()));
    }
    assert_eq!(count.get(), 3);
    drop(tracked);
    assert_eq!(count.get(), 5);
}
#[cfg(feature = "slab-array")]
mod slabs {
    use super::*;
    use unyk::collections::SlabArray;
    #[test]
    fn with_first_stores_non_clone_value_in_singleton_first_slab() {
        let count = Rc::new(Cell::new(0));
        let values = SlabArray::with_first(Tracked(count.clone()));
        assert_eq!(values.len(), 1);
        assert_eq!(values.slab_count(), 1);
        assert!(std::ptr::eq(
            values.get(1).unwrap(),
            values.get_slab(0).unwrap().first().unwrap()
        ));
        assert!(values.get(2).is_none());
        assert_eq!(count.get(), 0);
        drop(values);
        assert_eq!(count.get(), 1);
    }

    #[test]
    fn growth_preserves_values_addresses_and_one_based_indexing() {
        let mut values = SlabArray::new();
        values.grow_with(|index| index);
        let first = values.get(1).unwrap() as *const usize;
        for _ in 0..7 {
            values.grow_with(|index| index);
        }
        assert_eq!(values.get(1).unwrap() as *const usize, first);
        assert!(values.get(0).is_none());
        assert!(values.get(values.len() + 1).is_none());
        for i in 1..=values.len() {
            let (slab, offset) = SlabArray::<usize>::decode_index(i);
            assert_eq!(values.get_from_parts(slab, offset), Some(&i));
        }
    }
    #[test]
    fn initializer_panic_drops_only_new_prefix_and_preserves_published_slabs() {
        let count = Rc::new(Cell::new(0));
        let mut values = SlabArray::new();
        values.grow_with(|_| Tracked(count.clone()));
        values.grow_with(|_| Tracked(count.clone()));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| values.grow_with(|i| {
                assert_ne!(i, 6, "injected initialization failure");
                Tracked(count.clone())
            })))
            .is_err()
        );
        assert_eq!(values.len(), 3);
        assert_eq!(count.get(), 2);
        drop(values);
        assert_eq!(count.get(), 5);
    }
    #[test]
    fn destructor_panic_still_drops_the_remaining_slabs() {
        struct Bomb {
            id: usize,
            drops: Rc<Cell<usize>>,
            fired: Rc<Cell<bool>>,
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
                if self.id == 2 && !self.fired.replace(true) {
                    panic!("injected destructor failure");
                }
            }
        }
        let drops = Rc::new(Cell::new(0));
        let fired = Rc::new(Cell::new(false));
        let mut values = SlabArray::new();
        for _ in 0..3 {
            values.grow_with(|id| Bomb {
                id,
                drops: drops.clone(),
                fired: fired.clone(),
            });
        }
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(values))).is_err());
        assert_eq!(drops.get(), 7);
    }
}
#[cfg(feature = "slab-pool")]
#[test]
fn pool_reuses_released_slots_without_moving_live_values_or_double_dropping() {
    use unyk::collections::SlabPool;
    let drops = Rc::new(Cell::new(0));
    let mut pool = SlabPool::new();
    let mut handles = Vec::new();
    for _ in 0..32 {
        handles.push(pool.acquire(Tracked(drops.clone())));
    }
    // SAFETY: the first acquired slot remains occupied until the pool is dropped.
    let first = unsafe { pool.get(handles[0]) } as *const Tracked;
    let removed = handles[10];
    // SAFETY: removed was acquired, is occupied, and has no outstanding references.
    let taken = unsafe { pool.take(removed) };
    assert!(!pool.is_occupied(removed));
    assert_eq!(drops.get(), 0);
    drop(taken);
    let reused = pool.acquire(Tracked(drops.clone()));
    assert_eq!(reused, removed);
    assert_eq!(unsafe { pool.get(handles[0]) } as *const Tracked, first);
    for handle in handles {
        let (s, o) = SlabPool::<Tracked>::decode_index(handle);
        assert_eq!(SlabPool::<Tracked>::encode_index(s, o), handle);
    }
    drop(pool);
    assert_eq!(drops.get(), 33);
}

#[cfg(feature = "slab-pool")]
#[test]
fn pool_allocations_respect_alignment_and_support_zero_sized_values() {
    use unyk::collections::SlabPool;
    #[repr(align(256))]
    struct Aligned(u64);
    let mut pool = SlabPool::new();
    let handles = (0..20)
        .map(|i| pool.acquire(Aligned(i)))
        .collect::<Vec<_>>();
    for (i, handle) in handles.iter().copied().enumerate() {
        // SAFETY: each handle denotes a live initialized slot; the reference ends before release.
        let value = unsafe { pool.get(handle) };
        assert_eq!(value as *const Aligned as usize % 256, 0);
        assert_eq!(value.0, i as u64);
    }
    let mut zero = SlabPool::new();
    let handle = zero.acquire(());
    assert!(zero.is_occupied(handle));
    // SAFETY: this live occupied slot has no outstanding references and is released once.
    unsafe { zero.release(handle) };
    assert!(!zero.is_occupied(handle));
    assert_eq!(zero.acquire(()), handle);
}

#[cfg(feature = "slab-array")]
#[test]
fn slab_bulk_clone_failure_reclaims_clones_and_preserves_published_state() {
    use unyk::collections::SlabArray;
    struct Bomb {
        clones: Rc<Cell<usize>>,
        drops: Rc<Cell<usize>>,
    }
    impl Clone for Bomb {
        fn clone(&self) -> Self {
            let count = self.clones.get() + 1;
            self.clones.set(count);
            assert_ne!(count, 3);
            Self {
                clones: self.clones.clone(),
                drops: self.drops.clone(),
            }
        }
    }
    impl Drop for Bomb {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }
    let clones = Rc::new(Cell::new(0));
    let drops = Rc::new(Cell::new(0));
    let mut array = SlabArray::new();
    array.grow_with(|_| Bomb {
        clones: clones.clone(),
        drops: drops.clone(),
    });
    array.grow_with(|_| Bomb {
        clones: clones.clone(),
        drops: drops.clone(),
    });
    let source = std::array::from_fn::<_, 4, _>(|_| Bomb {
        clones: clones.clone(),
        drops: drops.clone(),
    });
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || array.grow_with_values(&source)
        ))
        .is_err()
    );
    assert_eq!(array.len(), 3);
    assert_eq!(drops.get(), 2);
    drop(array);
    drop(source);
    assert_eq!(drops.get(), 9);
}

#[cfg(feature = "slab-array")]
#[test]
fn zero_sized_slabs_still_drop_every_logical_element() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use unyk::collections::SlabArray;
    static DROPS: AtomicUsize = AtomicUsize::new(0);
    struct Zst;
    impl Drop for Zst {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }
    let mut values = SlabArray::new();
    for _ in 0..6 {
        values.grow_with(|_| Zst);
    }
    assert_eq!(values.len(), 63);
    assert_eq!(DROPS.load(Ordering::SeqCst), 0);
    drop(values);
    assert_eq!(DROPS.load(Ordering::SeqCst), 63);
}
