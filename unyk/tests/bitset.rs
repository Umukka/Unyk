#![cfg(feature = "bitset")]

use unyk::collections::{BitSet, BitSetU8};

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
    let from_bytes = BitSet::<2>::from_bytes([0b1000_0001, 0b1000_0000]);
    assert_eq!(from_bytes.as_bytes(), &[0b1000_0001, 0b1000_0000]);
    assert_eq!(from_bytes.iter().collect::<Vec<_>>(), [0, 7, 15]);

    let collected: BitSet<2> = [1usize, 9, 1].into_iter().collect();
    assert_eq!(collected.iter().collect::<Vec<_>>(), [1, 9]);
    assert_eq!(collected.len(), 2);

    let empty = BitSet::<0>::default();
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
    let set = BitSet::<1>::new();
    let _ = set.contains(8);
}
