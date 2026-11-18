#![cfg(feature = "slab-pool")]
use unyk::collections::SlabPool;

#[test]
fn bitmap_access_and_iteration_match_an_independent_live_handle_map() {
    use std::collections::BTreeMap;
    let mut pool = SlabPool::new();
    let mut live = BTreeMap::new();
    let mut seed = 23u32;
    for step in 0..1500 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        if live.is_empty() || seed % 3 != 0 {
            let handle = pool.acquire(step);
            assert_eq!(live.insert(handle, step), None);
        } else {
            let handle = *live.keys().nth(seed as usize % live.len()).unwrap();
            assert_eq!(pool.take(handle), live.remove(&handle));
            assert_eq!(pool.get(handle), None);
        }
        assert_eq!(pool.len(), live.len());
        assert_eq!(pool.is_empty(), live.is_empty());
        assert_eq!(
            pool.iter()
                .map(|(handle, &value)| (handle, value))
                .collect::<Vec<_>>(),
            live.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>()
        );
        for handle in [0, 1, 2, 7, 8, 31, 32, 63, 64, usize::MAX] {
            assert_eq!(pool.get(handle), live.get(&handle));
            assert_eq!(pool.is_occupied(handle), live.contains_key(&handle));
        }
    }
}

#[test]
fn mutable_iteration_holds_disjoint_references_across_both_ends_and_holes() {
    for length in [0, 1, 2, 3, 7, 8, 31, 32, 65, 130] {
        for front_count in 0..=length {
            let mut pool = SlabPool::new();
            let handles: Vec<_> = (0..length).map(|value| pool.acquire(value)).collect();
            for &handle in handles.iter().step_by(3) {
                assert!(pool.release(handle));
            }
            let expected: Vec<_> = pool
                .iter()
                .map(|(handle, &value)| (handle, value))
                .collect();
            let mut iter = (&mut pool).into_iter();
            let split = front_count.min(expected.len());
            let mut refs = Vec::new();
            for &(handle, value) in &expected[..split] {
                let (actual, reference) = iter.next().unwrap();
                assert_eq!((actual, *reference), (handle, value));
                refs.push(reference);
            }
            for &(handle, value) in expected[split..].iter().rev() {
                let (actual, reference) = iter.next_back().unwrap();
                assert_eq!((actual, *reference), (handle, value));
                refs.push(reference);
            }
            assert_eq!(iter.len(), 0);
            assert!(iter.next().is_none());
            assert!(iter.next_back().is_none());
            for value in refs {
                *value += 1000;
            }
            for (handle, value) in expected {
                assert_eq!(pool[handle], value + 1000);
            }
        }
    }
}

#[test]
fn access_variants_check_occupancy_and_coordinates() {
    let mut pool = SlabPool::new();
    assert!(pool.get(0).is_none());
    assert!(pool.get_mut(usize::MAX).is_none());
    let handle = pool.acquire(10);
    let (slab, offset) = SlabPool::<i32>::decode_index(handle);
    assert_eq!(pool.get_from_parts(slab, offset), Some(&10));
    *pool.get_mut_from_parts(slab, offset).unwrap() = 20;
    *pool.get_mut_strict(handle) += 1;
    assert_eq!(*pool.get_strict(handle), 21);
    assert_eq!(*pool.get_from_parts_strict(slab, offset), 21);
    *pool.get_mut_from_parts_strict(slab, offset) += 1;
    // SAFETY: handle and coordinates select an occupied initialized slot.
    unsafe {
        assert_eq!(*pool.get_unchecked(handle), 22);
        *pool.get_unchecked_mut(handle) += 1;
        assert_eq!(*pool.get_from_parts_unchecked(slab, offset), 23);
        *pool.get_mut_from_parts_unchecked(slab, offset) += 1;
    }
    assert_eq!(pool[handle], 24);
    pool[handle] = 25;
    assert_eq!(pool.get(handle), Some(&25));
    assert!(pool.get_from_parts(255, usize::MAX).is_none());
    assert!(pool.get_mut_from_parts(slab, usize::MAX).is_none());
    assert!(pool.release(handle));
    assert!(pool.get(handle).is_none());
    assert!(pool.get_from_parts(slab, offset).is_none());
    assert!(std::panic::catch_unwind(|| pool[handle]).is_err());
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.get_mut_strict(0);
        }))
        .is_err()
    );
}

#[test]
fn reservations_initialize_without_forming_references_to_uninitialized_values() {
    let mut pool = SlabPool::<String>::new();
    // SAFETY: the reserved slot is initialized via raw write before reading or destruction.
    let handle = unsafe { pool.acquire_uninit() };
    assert!(pool.is_occupied(handle));
    // SAFETY: handle is an allocated, currently uninitialized reservation.
    unsafe { pool.get_unchecked_ptr(handle).write(String::from("ready")) };
    assert_eq!(pool[handle], "ready");
    assert_eq!(
        pool.iter()
            .map(|(i, v)| (i, v.as_str()))
            .collect::<Vec<_>>(),
        [(handle, "ready")]
    );
}

#[test]
fn release_clears_occupancy_before_a_destructor_panics() {
    use std::{cell::Cell, rc::Rc};
    struct Bomb(Rc<Cell<usize>>, bool);
    impl Drop for Bomb {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
            if self.1 {
                panic!("injected drop failure");
            }
        }
    }
    let count = Rc::new(Cell::new(0));
    let mut pool = SlabPool::new();
    let handle = pool.acquire(Bomb(count.clone(), true));
    let survivor = pool.acquire(Bomb(count.clone(), false));
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert!(pool.release(handle));
        }))
        .is_err()
    );
    assert!(!pool.is_occupied(handle));
    assert!(pool.get(handle).is_none());
    assert_eq!(pool.len(), 1);
    assert_eq!(pool.iter().next().unwrap().0, survivor);
    assert_eq!(pool.acquire(Bomb(count.clone(), false)), handle);
    drop(pool);
    assert_eq!(count.get(), 3);
}

#[test]
fn checked_removal_rejects_invalid_handles_without_changing_live_entries() {
    let mut pool = SlabPool::new();
    let handle = pool.acquire(String::from("kept"));
    for invalid in [0, handle + 1, usize::MAX] {
        assert_eq!(pool.take(invalid), None);
        assert!(!pool.release(invalid));
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[handle], "kept");
    }
    assert_eq!(pool.take(handle).as_deref(), Some("kept"));
    assert_eq!(pool.take(handle), None);
    assert!(!pool.release(handle));
    assert!(pool.is_empty());
    assert_eq!(pool.acquire(String::from("reused")), handle);
    assert!(pool.release(handle));
    assert!(!pool.release(handle));
    assert!(pool.is_empty());
}

#[test]
fn strict_and_unchecked_removal_preserve_ownership_and_reuse_slots() {
    let mut pool = SlabPool::new();
    let handle = pool.acquire(String::from("strict"));
    assert_eq!(pool.take_strict(handle), "strict");
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.take_strict(handle)))
            .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.release_strict(0))).is_err()
    );
    assert!(pool.is_empty());
    let handle = pool.acquire(String::from("drop"));
    pool.release_strict(handle);
    let handle = pool.acquire(String::from("unchecked"));
    // SAFETY: handle is an initialized occupied slot, removed exactly once.
    assert_eq!(unsafe { pool.take_unchecked(handle) }, "unchecked");
    let handle = pool.acquire(String::from("unchecked drop"));
    // SAFETY: handle has been acquired again and has not been released.
    unsafe { pool.release_unchecked(handle) };
    assert!(pool.is_empty());
    assert_eq!(pool.iter().len(), 0);
}

#[test]
fn every_removal_policy_frees_slots_before_panicking_destructors() {
    use std::{cell::Cell, rc::Rc};
    struct Bomb(Rc<Cell<usize>>, bool);
    impl Drop for Bomb {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
            assert!(!self.1, "injected drop failure");
        }
    }
    for policy in 0..3 {
        let count = Rc::new(Cell::new(0));
        let mut pool = SlabPool::new();
        let handle = pool.acquire(Bomb(count.clone(), true));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            match policy {
                0 => {
                    pool.release(handle);
                }
                1 => pool.release_strict(handle),
                // SAFETY: handle is an initialized occupied slot.
                _ => unsafe { pool.release_unchecked(handle) },
            }
        }));
        assert!(result.is_err());
        assert_eq!(count.get(), 1);
        assert!(!pool.is_occupied(handle));
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.acquire(Bomb(count.clone(), false)), handle);
        drop(pool);
        assert_eq!(count.get(), 2);
    }
}
