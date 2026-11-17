//! Model-based operations, storage transitions, and initialization ownership.
use std::{cell::Cell, rc::Rc};

#[derive(Debug)]
struct Tracked(Rc<Cell<usize>>);
impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[cfg(feature = "small-vec")]
mod small {
    use super::*;
    use unyk::collections::{ReserveError, SmallVec};

    #[test]
    fn operations_match_vec_across_storage_transitions() {
        let mut actual = SmallVec::<i32, 4>::new();
        let mut expected = Vec::new();
        let mut seed = 42u32;
        for step in 0..2000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match seed % 7 {
                0 => {
                    actual.push(step);
                    expected.push(step);
                }
                1 => {
                    let i = seed as usize % (expected.len() + 1);
                    actual.insert(i, step);
                    expected.insert(i, step);
                }
                2 if !expected.is_empty() => {
                    let i = seed as usize % expected.len();
                    assert_eq!(actual.remove(i), expected.remove(i));
                }
                3 if !expected.is_empty() => {
                    let i = seed as usize % expected.len();
                    assert_eq!(actual.swap_remove(i), expected.swap_remove(i));
                }
                4 => {
                    assert_eq!(actual.pop(), expected.pop());
                }
                5 => {
                    actual.shrink_to_fit();
                }
                _ => {
                    let len = seed as usize % 20;
                    actual.resize(len, step);
                    expected.resize(len, step);
                }
            }
            assert_eq!(actual.as_slice(), expected);
            assert!(actual.capacity() >= actual.len());
        }
    }
    #[test]
    fn spill_shrink_split_append_and_zero_inline_capacity() {
        let mut values = SmallVec::<String, 2>::from_fn(6, |i| i.to_string());
        assert!(values.is_spilled());
        let mut tail = values.split_off(2);
        assert_eq!(&*values, ["0", "1"]);
        values.shrink_to_fit();
        assert!(!values.is_spilled());
        values.append(&mut tail);
        assert!(tail.is_empty());
        assert_eq!(&*values, ["0", "1", "2", "3", "4", "5"]);
        let mut no_inline = SmallVec::<String, 0>::new();
        no_inline.push("heap".into());
        assert!(no_inline.is_spilled());
        no_inline.clear();
        no_inline.shrink_to_fit();
        assert!(!no_inline.is_spilled());
    }
    #[test]
    fn failure_and_many_references_preserve_state() {
        let mut values = SmallVec::<u64, 2>::from([1, 2, 3]);
        assert_eq!(
            values.try_reserve(usize::MAX),
            Err(ReserveError::CapacityOverflow)
        );
        assert_eq!(&*values, [1, 2, 3]);
        let [last, first] = values.get_many_mut([2, 0]).unwrap();
        *last += 10;
        *first += 20;
        assert_eq!(&*values, [21, 2, 13]);
        assert!(values.get_many_mut([0, 0]).is_none());
        assert!(values.get_many_mut([0, 3]).is_none());
        assert_eq!(values.get_many_mut::<0>([]).unwrap().len(), 0);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                values.get_many_mut_strict([1, 1]);
            }))
            .is_err()
        );
        // SAFETY: the indices are valid and distinct.
        let [a, b] = unsafe { values.get_many_mut_unchecked([0, 2]) };
        std::mem::swap(a, b);
        assert_eq!(&*values, [13, 2, 21]);
    }
    #[test]
    fn mixed_consumption_and_spill_drop_each_value_once() {
        for count in [0, 1, 2, 3, 12] {
            let drops = Rc::new(Cell::new(0));
            let mut vec = SmallVec::<Tracked, 2>::from_fn(count, |_| Tracked(drops.clone()));
            vec.reserve(20);
            vec.shrink_to_fit();
            let mut iter = vec.into_iter();
            drop(iter.next());
            drop(iter.next_back());
            drop(iter);
            assert_eq!(drops.get(), count);
        }
    }
    #[test]
    fn aligned_and_zero_sized_values() {
        #[repr(align(256))]
        struct Aligned(u8);
        let values = SmallVec::<Aligned, 1>::from_fn(4, |i| Aligned(i as u8));
        assert_eq!(values.as_ptr() as usize % 256, 0);
        assert_eq!(values[3].0, 3);
        let mut values = SmallVec::<(), 0>::new();
        for _ in 0..100 {
            values.push(());
        }
        assert_eq!(values.len(), 100);
        values.truncate(12);
        assert_eq!(values.into_iter().count(), 12);
    }
    #[test]
    fn initializer_panics_drop_completed_prefixes() {
        let drops = Rc::new(Cell::new(0));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            SmallVec::<Tracked, 2>::from_fn(8, |i| {
                assert_ne!(i, 5);
                Tracked(drops.clone())
            })
        }));
        assert!(result.is_err());
        assert_eq!(drops.get(), 5);
    }
}

#[cfg(feature = "slab-vec")]
mod slab {
    use super::*;
    use unyk::collections::SlabVec;
    #[test]
    fn operations_match_vec_with_one_based_indices() {
        let mut actual = SlabVec::new();
        let mut expected = Vec::new();
        let mut seed = 42u32;
        for step in 0..2000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match seed % 7 {
                0 => {
                    actual.push(step);
                    expected.push(step);
                }
                1 => {
                    let i = seed as usize % (expected.len() + 1);
                    actual.insert(i + 1, step);
                    expected.insert(i, step);
                }
                2 if !expected.is_empty() => {
                    let i = seed as usize % expected.len();
                    assert_eq!(actual.remove(i + 1), expected.remove(i));
                }
                3 if !expected.is_empty() => {
                    let i = seed as usize % expected.len();
                    assert_eq!(actual.swap_remove(i + 1), expected.swap_remove(i));
                }
                4 => {
                    assert_eq!(actual.pop(), expected.pop());
                }
                5 => {
                    actual.reserve(10);
                }
                _ => {
                    let len = seed as usize % 20;
                    actual.resize(len, step);
                    expected.resize(len, step);
                }
            }
            assert_eq!(actual.iter().copied().collect::<Vec<_>>(), expected);
            assert_eq!(actual.len(), expected.len());
            assert!(actual.get(0).is_none());
            for (i, value) in expected.iter().enumerate() {
                assert_eq!(&actual[i + 1], value);
            }
        }
    }
    #[test]
    fn growth_preserves_addresses_and_slabs_only_expose_initialized_values() {
        let mut values = SlabVec::from_fn(4, |i| i as i32);
        let addresses: Vec<_> = values.iter().map(|v| v as *const i32).collect();
        values.reserve(128);
        for i in 5..100 {
            values.push(i);
        }
        for (i, address) in addresses.into_iter().enumerate() {
            assert_eq!(values.get(i + 1).unwrap() as *const _, address);
        }
        values.truncate(4);
        assert_eq!(
            values.slabs().map(|s| s.len()).collect::<Vec<_>>(),
            [1, 2, 1]
        );
        assert_eq!(values.get_slab(2), Some(&[4][..]));
        assert!(values.get_slab(3).unwrap().is_empty());
        for slab in values.slabs_mut() {
            for value in slab {
                *value *= 2;
            }
        }
        assert_eq!(values.iter().copied().collect::<Vec<_>>(), [2, 4, 6, 8]);
    }
    #[test]
    fn simultaneous_references_within_and_across_slabs() {
        let mut values = SlabVec::from_fn(8, |i| i);
        let [a, b, c, d] = values.get_many_mut([3, 2, 8, 1]).unwrap();
        *a = 30;
        *b = 20;
        *c = 80;
        *d = 10;
        assert_eq!(values[3], 30);
        assert_eq!(values[2], 20);
        assert_eq!(values[8], 80);
        assert_eq!(values[1], 10);
        for indices in [[0, 1], [1, 9], [2, 2]] {
            assert!(values.get_many_mut(indices).is_none());
        }
        assert_eq!(values.get_many_mut::<0>([]).unwrap().len(), 0);
        let refs: Vec<_> = values.iter_mut().collect();
        assert_eq!(refs.len(), 8);
    }
    #[test]
    fn split_append_retain_and_owning_iteration() {
        let mut values = SlabVec::from_fn(12, |i| i.to_string());
        let mut tail = values.split_off(4);
        assert_eq!(values.len(), 3);
        assert_eq!(tail.first().unwrap(), "4");
        values.append(&mut tail);
        assert!(tail.is_empty());
        values.retain(|v| v.parse::<usize>().unwrap() % 2 == 0);
        assert_eq!(
            values.into_iter().collect::<Vec<_>>(),
            ["2", "4", "6", "8", "10", "12"]
        );
        let drops = Rc::new(Cell::new(0));
        let mut iter = SlabVec::from_fn(12, |_| Tracked(drops.clone())).into_iter();
        drop(iter.next());
        drop(iter.next_back());
        drop(iter);
        assert_eq!(drops.get(), 12);
    }
    #[test]
    fn initializer_panic_drops_only_completed_values() {
        let drops = Rc::new(Cell::new(0));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            SlabVec::from_fn(12, |i| {
                assert_ne!(i, 6);
                Tracked(drops.clone())
            })
        }));
        assert!(result.is_err());
        assert_eq!(drops.get(), 5);
    }
    #[test]
    fn truncate_panic_drops_the_entire_removed_tail_across_slabs() {
        struct Bomb {
            id: usize,
            drops: Rc<Cell<usize>>,
            fired: Rc<Cell<bool>>,
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
                if self.id == 3 && !self.fired.replace(true) {
                    panic!("injected drop failure");
                }
            }
        }
        let drops = Rc::new(Cell::new(0));
        let fired = Rc::new(Cell::new(false));
        let mut values = SlabVec::from_fn(15, |id| Bomb {
            id,
            drops: drops.clone(),
            fired: fired.clone(),
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| values.truncate(1)));
        assert!(result.is_err());
        assert_eq!(values.len(), 1);
        assert_eq!(drops.get(), 14);
        drop(values);
        assert_eq!(drops.get(), 15);
    }
    #[test]
    fn zero_sized_values_drop_once_per_logical_element() {
        static DROPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        struct Zst;
        impl Drop for Zst {
            fn drop(&mut self) {
                DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let mut values = SlabVec::from_fn(31, |_| Zst);
        let [_, _, _] = values.get_many_mut([1, 2, 31]).unwrap();
        values.truncate(12);
        let mut iter = values.into_iter();
        drop(iter.next());
        drop(iter.next_back());
        drop(iter);
        assert_eq!(DROPS.load(std::sync::atomic::Ordering::Relaxed), 31);
    }
}

#[cfg(feature = "slab-vec")]
#[test]
fn slab_mutable_iterators_support_every_mixed_direction_split() {
    use unyk::collections::SlabVec;
    for length in 0..40 {
        for front_count in 0..=length {
            let mut values = SlabVec::from_fn(length, |i| i);
            values.reserve(100);
            let mut iter = (&mut values).into_iter();
            let mut references = Vec::new();
            for _ in 0..front_count {
                references.push(iter.next().unwrap());
            }
            while let Some(value) = iter.next_back() {
                references.push(value);
            }
            assert_eq!(iter.len(), 0);
            assert!(iter.next().is_none());
            assert!(iter.next_back().is_none());
            for value in references {
                *value += 100;
            }
            assert!(
                values
                    .iter()
                    .enumerate()
                    .all(|(i, value)| *value == i + 101)
            );
            assert_eq!(
                values.iter().rev().copied().collect::<Vec<_>>(),
                (101..101 + length).rev().collect::<Vec<_>>()
            );
        }
    }
}

#[cfg(feature = "slab-vec")]
#[test]
fn slab_sort_is_stable_shrink_preserves_addresses_and_drain_compacts() {
    use unyk::collections::SlabVec;
    let mut values = SlabVec::from([(2, 'a'), (1, 'b'), (2, 'c'), (1, 'd'), (0, 'e')]);
    values.sort_by_key(|v| v.0);
    assert_eq!(
        values.iter().copied().collect::<Vec<_>>(),
        [(0, 'e'), (1, 'b'), (1, 'd'), (2, 'a'), (2, 'c')]
    );
    let address = values.get(1).unwrap() as *const _;
    values.reserve(100);
    values.shrink_to_fit();
    assert_eq!(values.capacity(), 7);
    assert_eq!(values.get(1).unwrap() as *const _, address);
    assert_eq!(
        values.drain(2..=4).rev().collect::<Vec<_>>(),
        [(2, 'a'), (1, 'd'), (1, 'b')]
    );
    assert_eq!(
        values.iter().copied().collect::<Vec<_>>(),
        [(0, 'e'), (2, 'c')]
    );
    assert_eq!(values.drain(2..2).count(), 0);
    assert_eq!(values.drain(..).count(), 2);
    assert!(values.is_empty());
    values.shrink_to_fit();
    assert_eq!(values.capacity(), 0);
}

#[cfg(feature = "small-vec")]
#[test]
fn small_drain_and_retain_are_ordered_and_panic_safe() {
    use unyk::collections::SmallVec;
    let mut values = SmallVec::<i32, 2>::from([1, 2, 3, 4, 5, 6]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        values.retain_mut(|value| {
            assert_ne!(*value, 5);
            *value % 2 == 0
        })
    }));
    assert!(result.is_err());
    assert_eq!(&*values, [2, 4, 5, 6]);
    assert_eq!(values.drain(1..=2).rev().collect::<Vec<_>>(), [5, 4]);
    assert_eq!(&*values, [2, 6]);
    values.extend([6, 6, 7, 7, 8]);
    values.dedup();
    assert_eq!(&*values, [2, 6, 7, 8]);
    values.retain(|value| *value % 2 == 0);
    assert_eq!(&*values, [2, 6, 8]);
    assert_eq!(values.drain(..).count(), 3);
    assert!(values.is_empty());
}

#[cfg(feature = "slab-vec")]
#[test]
fn slab_retain_survives_predicate_panics_and_dedup_spans_slabs() {
    use unyk::collections::SlabVec;
    let mut values = SlabVec::from([1, 2, 3, 4, 5, 6]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        values.retain_mut(|value| {
            assert_ne!(*value, 5);
            *value % 2 == 0
        })
    }));
    assert!(result.is_err());
    assert_eq!(values.iter().copied().collect::<Vec<_>>(), [2, 4, 5, 6]);
    values.extend([6, 6, 7, 7, 8]);
    values.dedup();
    assert_eq!(
        values.iter().copied().collect::<Vec<_>>(),
        [2, 4, 5, 6, 7, 8]
    );
    values.reverse();
    assert_eq!(values.into_iter().collect::<Vec<_>>(), [8, 7, 6, 5, 4, 2]);
}

#[cfg(feature = "small-vec")]
#[test]
fn small_zero_sized_destructors_follow_logical_length() {
    use unyk::collections::SmallVec;
    static DROPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    struct Zst;
    impl Drop for Zst {
        fn drop(&mut self) {
            DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let mut values = SmallVec::<Zst, 2>::from_fn(20, |_| Zst);
    let [_, _, _] = values.get_many_mut([0, 1, 19]).unwrap();
    values.truncate(4);
    values.shrink_to_fit();
    let mut iter = values.into_iter();
    drop(iter.next());
    drop(iter.next_back());
    drop(iter);
    assert_eq!(DROPS.load(std::sync::atomic::Ordering::Relaxed), 20);
}

#[cfg(all(feature = "serde", feature = "small-vec", feature = "slab-vec"))]
#[test]
fn growable_vectors_serialize_only_initialized_values() {
    use unyk::collections::{SlabVec, SmallVec};
    let mut small = SmallVec::<String, 2>::from_fn(5, |i| i.to_string());
    small.reserve(50);
    let mut slab = SlabVec::from_fn(5, |i| (i - 1).to_string());
    slab.reserve(50);
    let json = "[\"0\",\"1\",\"2\",\"3\",\"4\"]";
    assert_eq!(serde_json::to_string(&small).unwrap(), json);
    assert_eq!(serde_json::to_string(&slab).unwrap(), json);
    assert_eq!(
        serde_json::from_str::<SmallVec<String, 2>>(json).unwrap(),
        small
    );
    assert_eq!(serde_json::from_str::<SlabVec<String>>(json).unwrap(), slab);
}

#[cfg(all(feature = "small-vec", feature = "slab-vec"))]
#[test]
fn cloning_failure_destroys_completed_clones_and_preserves_sources() {
    use unyk::collections::{SlabVec, SmallVec};
    struct Bomb {
        calls: Rc<Cell<usize>>,
        drops: Rc<Cell<usize>>,
    }
    impl Clone for Bomb {
        fn clone(&self) -> Self {
            let count = self.calls.get() + 1;
            self.calls.set(count);
            assert_ne!(count, 4, "injected clone failure");
            Self {
                calls: self.calls.clone(),
                drops: self.drops.clone(),
            }
        }
    }
    impl Drop for Bomb {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }
    for use_slab in [false, true] {
        let calls = Rc::new(Cell::new(0));
        let drops = Rc::new(Cell::new(0));
        if use_slab {
            let source = SlabVec::from_fn(10, |_| Bomb {
                calls: calls.clone(),
                drops: drops.clone(),
            });
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| source.clone())).is_err()
            );
            assert_eq!(source.len(), 10);
            assert_eq!(drops.get(), 3);
            drop(source);
        } else {
            let source = SmallVec::<Bomb, 2>::from_fn(10, |_| Bomb {
                calls: calls.clone(),
                drops: drops.clone(),
            });
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| source.clone())).is_err()
            );
            assert_eq!(source.len(), 10);
            assert_eq!(drops.get(), 3);
            drop(source);
        }
        assert_eq!(drops.get(), 13);
    }
}
