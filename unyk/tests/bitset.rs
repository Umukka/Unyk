#![cfg(feature = "bitset")]

use unyk::collections::{BitSetU8, FixedBitSet};

#[test]
fn u8_domain_tracks_boundaries_duplicates_and_removal() {
    let mut set = BitSetU8::new();

    assert_eq!(BitSetU8::CAPACITY, 256);
    assert!(set.is_empty());
    assert_eq!(set.len(), 0);
    for value in [0, 7, 8, 255] {
        assert!(set.insert(value));
        assert!(!set.insert(value));
        assert!(set.contains(value));
    }

    assert_eq!(set.len(), 4);
    assert_eq!(set.iter().collect::<Vec<_>>(), [0, 7, 8, 255]);
    assert!(set.remove(8));
    assert!(!set.remove(8));
    assert!(!set.contains(8));
    assert_eq!(set.iter().collect::<Vec<_>>(), [0, 7, 255]);

    set.clear();
    assert!(set.is_empty());
    assert_eq!(set.len(), 0);
}

#[test]
fn generic_bitsets_support_bytes_and_index_collection() {
    let from_bytes = FixedBitSet::<2>::from_bytes([0b1000_0001, 0b1000_0000]);
    assert_eq!(from_bytes.as_bytes(), &[0b1000_0001, 0b1000_0000]);
    assert_eq!(from_bytes.iter().collect::<Vec<_>>(), [0, 7, 15]);

    let collected: FixedBitSet<2> = [1usize, 9, 1].into_iter().collect();
    assert_eq!(collected.iter().collect::<Vec<_>>(), [1, 9]);
    assert_eq!(collected.len(), 2);

    let empty = FixedBitSet::<0>::default();
    assert!(empty.is_empty());
    assert_eq!(empty.iter().len(), 0);
}

#[test]
fn u8_slice_conversion_and_extend_build_membership_sets() {
    let values = [3u8, 17, 255, 17];
    let mut set = BitSetU8::from(values.as_slice());
    assert_eq!(set.iter().collect::<Vec<_>>(), [3, 17, 255]);

    set.extend([0u8, 128]);
    assert_eq!(set.iter().collect::<Vec<_>>(), [0, 3, 17, 128, 255]);
}

#[test]
fn set_algebra_and_relations_match_membership_semantics() {
    let left: BitSetU8 = [1u8, 2, 7].into_iter().collect();
    let right: BitSetU8 = [2u8, 3, 7].into_iter().collect();

    assert_eq!(left.union(&right).iter().collect::<Vec<_>>(), [1, 2, 3, 7]);
    assert_eq!(left.intersection(&right).iter().collect::<Vec<_>>(), [2, 7]);
    assert_eq!(left.difference(&right).iter().collect::<Vec<_>>(), [1]);
    assert_eq!(
        left.symmetric_difference(&right).iter().collect::<Vec<_>>(),
        [1, 3]
    );
    assert!(left.is_subset(&left.union(&right)));
    assert!(left.difference(&right).is_disjoint(&right));
    assert!(!left.is_disjoint(&right));
}

#[test]
#[should_panic(expected = "bitset index out of bounds")]
fn access_beyond_fixed_capacity_panics() {
    let set = FixedBitSet::<1>::new();
    let _ = set.contains(8);
}

#[test]
fn borrowed_bit_views_preserve_padding_and_iterate_from_both_ends() {
    use unyk::collections::{BitSlice, BitSliceMut};
    for mask in 0..=255u8 {
        for capacity in 0..=16 {
            let bytes = [mask, !mask];
            let bits = BitSlice::new(&bytes, capacity);
            let expected: Vec<_> = (0..capacity)
                .filter(|&index| bytes[index / 8] & (1 << (index % 8)) != 0)
                .collect();
            assert_eq!(bits.len(), expected.len());
            for split in 0..=expected.len() {
                let mut iter = bits.iter();
                for &index in &expected[..split] {
                    assert_eq!(iter.next(), Some(index));
                }
                for &index in expected[split..].iter().rev() {
                    assert_eq!(iter.next_back(), Some(index));
                }
                assert_eq!(iter.len(), 0);
                assert_eq!(iter.next(), None);
                assert_eq!(iter.next_back(), None);
            }
            let mut storage = bytes;
            {
                let mut view = BitSliceMut::new(&mut storage, capacity);
                view.clear();
                assert!(view.is_empty());
                view.fill(true);
                assert_eq!(view.len(), capacity);
            }
            for index in 0..16 {
                let actual = storage[index / 8] & (1 << (index % 8)) != 0;
                let expected = index < capacity || bytes[index / 8] & (1 << (index % 8)) != 0;
                assert_eq!(actual, expected);
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn heap_bitsets_match_tree_sets_across_growth_and_shrink() {
    use std::collections::BTreeSet;
    use unyk::collections::BitSet;
    let mut actual = BitSet::new();
    let mut expected = BTreeSet::new();
    let mut seed = 1u32;
    for _ in 0..2000 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let index = seed as usize % 257;
        match seed % 3 {
            0 => assert_eq!(actual.insert(index), expected.insert(index)),
            1 => assert_eq!(actual.remove(index), expected.remove(&index)),
            _ => {
                actual.resize(index);
                expected.retain(|&value| value < index);
            }
        }
        assert_eq!(
            actual.iter().collect::<Vec<_>>(),
            expected.iter().copied().collect::<Vec<_>>()
        );
        assert_eq!(actual.len(), expected.len());
    }
    let mut padding = BitSet::with_capacity(9);
    padding.as_bits_mut().fill(true);
    padding.resize(3);
    padding.resize(16);
    assert_eq!(padding.iter().collect::<Vec<_>>(), [0, 1, 2]);
    assert!(!padding.contains(usize::MAX));
    assert!(!padding.remove(usize::MAX));
}

#[cfg(feature = "alloc")]
#[test]
fn heap_bitset_algebra_and_hash_ignore_storage_capacity() {
    use std::hash::{Hash, Hasher};
    use unyk::collections::BitSet;
    let a: BitSet = [0, 7, 9, 128].into_iter().collect();
    let b: BitSet = [7, 8, 9].into_iter().collect();
    assert_eq!(a.union(&b).iter().collect::<Vec<_>>(), [0, 7, 8, 9, 128]);
    assert_eq!(a.intersection(&b).iter().collect::<Vec<_>>(), [7, 9]);
    assert_eq!(a.difference(&b).iter().collect::<Vec<_>>(), [0, 128]);
    assert_eq!(
        a.symmetric_difference(&b).iter().collect::<Vec<_>>(),
        [0, 8, 128]
    );
    assert!(b.is_subset(&a.union(&b)));
    assert!(a.difference(&b).is_disjoint(&b));
    let mut larger = a.clone();
    larger.reserve(100);
    assert_eq!(a, larger);
    let mut x = std::collections::hash_map::DefaultHasher::new();
    let mut y = std::collections::hash_map::DefaultHasher::new();
    a.hash(&mut x);
    larger.hash(&mut y);
    assert_eq!(x.finish(), y.finish());
}
