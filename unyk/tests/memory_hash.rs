//! Valid pointer borrows, output initialization, and published hash vectors.
use unyk::ptr::{BasePtr, BasePtrMut};
#[test]
fn pointer_wrappers_access_only_their_borrowed_ranges() {
    let mut values = [1u32, 2, 3, 4];
    {
        let pointer = BasePtrMut::from(values.as_mut_slice());
        // SAFETY: the slice is initialized and exclusively borrowed, and 1..3 is in bounds.
        let middle = unsafe { pointer.slice_mut(1..3) };
        middle.copy_from_slice(&[20, 30]);
    }
    let pointer = BasePtr::from(values.as_slice());
    // SAFETY: offset three and range 1..3 lie in the live initialized shared slice.
    unsafe {
        assert_eq!(*pointer.at(3), 4);
        assert_eq!(pointer.slice(1..3), &[20, 30]);
    }
    let empty: &[u32] = &[];
    // SAFETY: the empty range uses the original slice's aligned non-null dangling pointer.
    assert!(unsafe { BasePtr::from(empty).slice(0..0) }.is_empty());
}
#[cfg(feature = "output-buffer")]
mod output {
    use core::mem::MaybeUninit;
    use unyk::mem::OutputBuffer;
    #[test]
    fn splits_and_bulk_writes_initialize_disjoint_prefixes() {
        let mut slots = [MaybeUninit::new(99u32); 6];
        let mut buffer = OutputBuffer::new(&mut slots);
        {
            let (left, mut right) = buffer.reborrow().split_at_mut(2);
            assert_eq!(left.len(), 2);
            right.write_slice(1, &[7, 8]);
        }
        buffer.write_slice(0, &[1, 2]);
        assert_eq!(
            slots.map(|x| unsafe { x.assume_init() }),
            [1, 2, 99, 7, 8, 99]
        );
    }
    #[test]
    fn invalid_range_panics_before_modifying_any_slot() {
        let mut slots = [MaybeUninit::new(9u8); 3];
        let mut buffer = OutputBuffer::new(&mut slots);
        for start in [2, usize::MAX] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || buffer.write_slice(start, &[1, 2])
                ))
                .is_err()
            );
        }
        // SAFETY: all slots were initialized before the failed writes.
        assert_eq!(slots.map(|x| unsafe { x.assume_init() }), [9; 3]);
    }
    #[test]
    fn cloning_failure_destroys_completed_clones() {
        use std::{cell::Cell, rc::Rc};
        struct Bomb {
            count: Rc<Cell<usize>>,
            dropped: Rc<Cell<usize>>,
        }
        impl Clone for Bomb {
            fn clone(&self) -> Self {
                let n = self.count.get() + 1;
                self.count.set(n);
                assert_ne!(n, 3);
                Self {
                    count: self.count.clone(),
                    dropped: self.dropped.clone(),
                }
            }
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                self.dropped.set(self.dropped.get() + 1);
            }
        }
        let count = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(0));
        let source = std::array::from_fn::<_, 4, _>(|_| Bomb {
            count: count.clone(),
            dropped: dropped.clone(),
        });
        let mut slots = [const { MaybeUninit::<Bomb>::uninit() }; 4];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| OutputBuffer::new(
                &mut slots
            )
            .write_cloned_slice(0, &source)))
            .is_err()
        );
        assert_eq!(dropped.get(), 2);
        drop(source);
        assert_eq!(dropped.get(), 6);
    }
}
#[cfg(feature = "fnv1a64")]
#[test]
fn fnv1a_matches_published_vectors_and_streaming_framing() {
    use core::hash::Hasher;
    use unyk::hash::Fnv1a64;
    for (input, expected) in [
        (b"".as_slice(), 0xcbf29ce484222325u64),
        (b"a", 0xaf63dc4c8601ec8c),
        (b"foobar", 0x85944171f73967e8),
    ] {
        assert_eq!(Fnv1a64::hash(input), expected);
        for split in 0..=input.len() {
            let mut hash = Fnv1a64::new();
            hash.update(&input[..split]);
            Hasher::write(&mut hash, &input[split..]);
            assert_eq!(Hasher::finish(&hash), expected);
        }
    }
}
