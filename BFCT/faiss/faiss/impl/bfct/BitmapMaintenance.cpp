/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Tree.h>

#include <algorithm>
#include <vector>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>

namespace faiss {

using namespace bfct_internal;

void BFCTTree::recompute_node_bitmap(idx_t node_id) {
    const BFCTNode& node = node_at(node_id);
    const size_t words = bitmap_words();
    if (leaves_have_no_bitmap()) {
        // A leaf has only its summary; an internal node's bitmap is the OR of
        // its children's, a leaf child's computed from its entries.
        const BFCTNodeLinks links = links_at(node_id);
        if (links.child_count == 0) {
            summarize_leaf_entries(node.leaf, summary_of(node_id));
            coarsen_leaf(node_id);
            return;
        }
        uint64_t* bitmap = bitmap_of(node_id);
        std::fill_n(bitmap, words, uint64_t(0));
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            const idx_t child_id = static_cast<idx_t>(links.first_child + child_idx);
            if (node_is_leaf(child_id)) {
                or_leaf_entries(node_at(child_id).leaf, bitmap);
                continue;
            }
            const uint64_t* child = bitmap_of(child_id);
            for (size_t word_idx = 0; word_idx < words; ++word_idx) {
                bitmap[word_idx] |= child[word_idx];
            }
        }
        refresh_node_summary(node_id);
        return;
    }
    uint64_t* bitmap = bitmap_of(node_id);
    std::fill_n(bitmap, words, uint64_t(0));

    const BFCTNodeLinks links = links_at(node_id);
    if (links.child_count == 0) {
        // A numerical attribute is encoded entry by entry (this leaf has no
        // bin columns). A label attribute's words are the OR of the live
        // entries' labels, read from the inverted lists (through the table for
        // label bins), as or_leaf_entries does, instead of expanding every
        // entry's labels into rows (size() * cat_words() words).
        const BFCTLeafStorage& leaf = node.leaf;
        for (size_t attr = 0; attr < attribute_schema.size(); ++attr) {
            const int attr_idx = static_cast<int>(attr);
            const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
            uint64_t* attr_words = bitmap + spec.bit_offset / 64;
            if (spec.kind == BFCTAttrKind::Numerical) {
                for (size_t i = 0; i < leaf.size(); ++i) {
                    if (leaf.is_deleted(i)) {
                        continue;
                    }
                    for_each_leaf_attr_word(
                            attribute_schema, leaf, i, attr_idx, [bitmap](uint32_t word_idx, uint64_t bits) {
                                bitmap[word_idx] |= bits;
                            });
                }
            } else if (spec.label_bins > 0) {
                const uint64_t* bins = leaf_label_bin_words(leaf, attr_idx);
                for (int word_idx = 0; word_idx < attribute_schema.attr_words(attr_idx); ++word_idx) {
                    attr_words[word_idx] |= bins[word_idx];
                }
            } else {
                leaf.or_live_label_words(
                        static_cast<size_t>(spec.value_slot), static_cast<size_t>(spec.cat_words), attr_words);
            }
        }
    } else {
        // The children are contiguous, so this folds one run of the arena.
        const uint64_t* child_bitmaps = bitmap_of(static_cast<idx_t>(links.first_child));
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            const uint64_t* child = child_bitmaps + static_cast<size_t>(child_idx) * words;
            for (size_t word_idx = 0; word_idx < words; ++word_idx) {
                bitmap[word_idx] |= child[word_idx];
            }
        }
    }
    refresh_node_summary(node_id);
}

void BFCTTree::refresh_node_summary(idx_t node_id) {
    uint64_t* summary = summary_of(node_id);
    if (summary == nullptr) {
        return;
    }
    if (const uint64_t* bitmap = bitmap_of(node_id)) {
        attribute_schema.summarize(bitmap, summary);
        if (uint64_t* coarse = coarse_of(node_id)) {
            attribute_schema.coarsen(bitmap, coarse);
        }
    } else {
        summarize_leaf_entries(node_at(node_id).leaf, summary);
        coarsen_leaf(node_id);
    }
}


// ---------------------------------------------------------------------------
// Leaves without a bitmap
// ---------------------------------------------------------------------------

const uint32_t* BFCTTree::input_bins(const float* num_attrs, uint32_t* bins) const {
    if (leaf_bin_columns() == 0 || num_attrs == nullptr) {
        return nullptr;
    }
    attribute_schema.encode_bins(num_attrs, bins);
    return bins;
}

uint64_t BFCTTree::leaf_entries_word(const BFCTLeafStorage& leaf, uint32_t word) const {
    const int attr_idx = attribute_schema.word_owner(word);
    FAISS_THROW_IF_NOT_MSG(attr_idx >= 0, "BFCT bitmap word is outside every attribute");
    const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
    // Attributes start on a word boundary, so bin b of the attribute is bit
    // b % 64 of its word b / 64.
    const uint32_t local = word - static_cast<uint32_t>(spec.bit_offset / 64);
    const size_t n = leaf.size();
    uint64_t value = 0;
    if (spec.kind == BFCTAttrKind::Numerical) {
        const uint32_t* bins = leaf.bin_column(static_cast<size_t>(spec.value_slot));
        for (size_t i = 0; i < n; ++i) {
            // A dead bin's word is far past the attribute.
            if ((bins[i] >> 6) == local) {
                value |= uint64_t(1) << (bins[i] & 63);
            }
        }
    } else if (spec.label_bins > 0) {
        value = leaf_label_bin_words(leaf, attr_idx)[local];
    } else {
        leaf.or_live_label_words(static_cast<size_t>(spec.value_slot) + local, 1, &value);
    }
    return value;
}

const uint64_t* BFCTTree::leaf_label_bin_words(const BFCTLeafStorage& leaf, int attr_idx) const {
    const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
    // Reused across calls (no allocation per leaf).
    thread_local std::vector<uint64_t> labels;
    thread_local std::vector<uint64_t> bins;
    labels.assign(static_cast<size_t>(spec.cat_words), 0);
    bins.assign(static_cast<size_t>(attribute_schema.attr_words(attr_idx)), 0);
    leaf.or_live_label_words(static_cast<size_t>(spec.value_slot), static_cast<size_t>(spec.cat_words), labels.data());
    attribute_schema.or_label_bins(attr_idx, labels.data(), bins.data());
    return bins.data();
}

void BFCTTree::or_leaf_entries(const BFCTLeafStorage& leaf, uint64_t* bitmap) const {
    const size_t n = leaf.size();
    for (size_t attr = 0; attr < attribute_schema.size(); ++attr) {
        const int attr_idx = static_cast<int>(attr);
        const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
        uint64_t* words = bitmap + spec.bit_offset / 64;
        if (spec.kind == BFCTAttrKind::Numerical) {
            const uint32_t* bins = leaf.bin_column(static_cast<size_t>(spec.value_slot));
            for (size_t i = 0; i < n; ++i) {
                if (bins[i] != kBFCTDeadBin) {
                    words[bins[i] >> 6] |= uint64_t(1) << (bins[i] & 63);
                }
            }
            continue;
        }
        if (spec.label_bins > 0) {
            const uint64_t* bins = leaf_label_bin_words(leaf, attr_idx);
            for (int word_idx = 0; word_idx < attribute_schema.attr_words(attr_idx); ++word_idx) {
                words[word_idx] |= bins[word_idx];
            }
            continue;
        }
        leaf.or_live_label_words(static_cast<size_t>(spec.value_slot), static_cast<size_t>(spec.cat_words), words);
    }
}

bool BFCTTree::leaf_entries_bucket_any(
        const BFCTLeafStorage& leaf,
        int attr_idx,
        int bucket,
        const uint64_t* label_bins) const {
    const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
    const size_t n = leaf.size();
    const int first = bucket * spec.bucket_words; // first word of the bucket
    const int end = std::min(first + spec.bucket_words, attribute_schema.attr_words(attr_idx));
    if (spec.kind == BFCTAttrKind::Numerical) {
        // Bins [64 * first, 64 * end); a dead bin is past every bucket.
        const uint32_t lo = static_cast<uint32_t>(64 * first);
        const uint32_t width = static_cast<uint32_t>(64 * (end - first) - 1);
        const uint32_t* bins = leaf.bin_column(static_cast<size_t>(spec.value_slot));
        for (size_t i = 0; i < n; ++i) {
            if (bins[i] - lo <= width) {
                return true;
            }
        }
        return false;
    }
    if (spec.label_bins > 0) {
        const uint64_t* bins = label_bins != nullptr ? label_bins : leaf_label_bin_words(leaf, attr_idx);
        for (int word_idx = first; word_idx < end; ++word_idx) {
            if (bins[word_idx] != 0) {
                return true;
            }
        }
        return false;
    }
    // Reused across calls (no allocation per leaf).
    thread_local std::vector<uint64_t> words;
    words.assign(static_cast<size_t>(end - first), 0);
    leaf.or_live_label_words(static_cast<size_t>(spec.value_slot + first), words.size(), words.data());
    for (const uint64_t word : words) {
        if (word != 0) {
            return true;
        }
    }
    return false;
}

void BFCTTree::summarize_leaf_entries(const BFCTLeafStorage& leaf, uint64_t* summary) const {
    const size_t n = leaf.size();
    for (size_t attr_idx = 0; attr_idx < attribute_schema.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = attribute_schema.spec(static_cast<int>(attr_idx));
        if (spec.summary_slot < 0) {
            continue;
        }
        uint64_t bits = 0;
        if (spec.kind == BFCTAttrKind::Categorical && spec.label_bins > 0) {
            const uint64_t* bins = leaf_label_bin_words(leaf, static_cast<int>(attr_idx));
            for (int word_idx = 0; word_idx < attribute_schema.attr_words(static_cast<int>(attr_idx)); ++word_idx) {
                if (bins[word_idx] != 0) {
                    bits |= uint64_t(1) << (word_idx / spec.bucket_words);
                }
            }
        } else if (spec.kind == BFCTAttrKind::Numerical) {
            const uint32_t* bins = leaf.bin_column(static_cast<size_t>(spec.value_slot));
            const uint32_t bucket_bins = 64 * static_cast<uint32_t>(spec.bucket_words);
            for (size_t i = 0; i < n; ++i) {
                if (bins[i] != kBFCTDeadBin) {
                    bits |= uint64_t(1) << (bins[i] / bucket_bins);
                }
            }
        } else {
            // Reused across calls (no allocation per leaf).
            thread_local std::vector<uint64_t> words;
            words.assign(static_cast<size_t>(spec.cat_words), 0);
            leaf.or_live_label_words(static_cast<size_t>(spec.value_slot), words.size(), words.data());
            for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
                if (words[static_cast<size_t>(word_idx)] != 0) {
                    bits |= uint64_t(1) << (word_idx / spec.bucket_words);
                }
            }
        }
        summary[spec.summary_slot] = bits;
    }
}

void BFCTTree::coarsen_leaf(idx_t leaf_id) {
    uint64_t* coarse = coarse_of(leaf_id);
    if (coarse == nullptr) {
        return;
    }
    for (size_t attr_idx = 0; attr_idx < attribute_schema.size(); ++attr_idx) {
        coarsen_leaf_entries(node_at(leaf_id).leaf, static_cast<int>(attr_idx), coarse);
    }
}

void BFCTTree::coarsen_leaf_entries(const BFCTLeafStorage& leaf, int attr_idx, uint64_t* entry) const {
    const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
    if (spec.coarse_word < 0) {
        return;
    }
    uint64_t* out = entry + spec.coarse_word;
    std::fill_n(out, spec.coarse_words, uint64_t(0));
    const size_t n = leaf.size();
    if (spec.kind == BFCTAttrKind::Numerical) {
        const uint32_t* bins = leaf.bin_column(static_cast<size_t>(spec.value_slot));
        for (size_t i = 0; i < n; ++i) {
            if (bins[i] != kBFCTDeadBin) {
                set_bit(out, coarse_bit_of(spec, static_cast<int>(bins[i])));
            }
        }
        return;
    }
    // Labels (their bins, with label bins) are copied exactly (coarse_group 1).
    if (spec.label_bins > 0) {
        const uint64_t* bins = leaf_label_bin_words(leaf, attr_idx);
        std::copy_n(bins, spec.coarse_words, out);
        return;
    }
    leaf.or_live_label_words(static_cast<size_t>(spec.value_slot), static_cast<size_t>(spec.cat_words), out);
}

void BFCTTree::or_node_words(idx_t node_id, const std::vector<uint32_t>& words, uint64_t* values) const {
    if (const uint64_t* bitmap = bitmap_of(node_id)) {
        for (size_t j = 0; j < words.size(); ++j) {
            values[j] |= bitmap[words[j]];
        }
        return;
    }
    const BFCTLeafStorage& leaf = node_at(node_id).leaf;
    // A label-bin attribute's words come from one encoding of the leaf (the
    // OR of every label column through the table), so the encoding is done
    // once per owner attribute, not once per word. `words` is sorted, so the
    // words of one owner are consecutive; the cache is still correct if not.
    int cached_owner = -1;
    const uint64_t* cached_bins = nullptr;
    for (size_t j = 0; j < words.size(); ++j) {
        const uint32_t word = words[j];
        const int attr_idx = attribute_schema.word_owner(word);
        FAISS_THROW_IF_NOT_MSG(attr_idx >= 0, "BFCT bitmap word is outside every attribute");
        const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
        if (spec.kind == BFCTAttrKind::Categorical && spec.label_bins > 0) {
            if (attr_idx != cached_owner) {
                cached_bins = leaf_label_bin_words(leaf, attr_idx);
                cached_owner = attr_idx;
            }
            values[j] |= cached_bins[word - static_cast<uint32_t>(spec.bit_offset / 64)];
            continue;
        }
        // leaf_entries_word does not touch the label-bin buffer, so
        // cached_bins stays valid.
        values[j] |= leaf_entries_word(leaf, word);
    }
}

void BFCTTree::refresh_leaf_summary(idx_t leaf_id, const std::vector<uint32_t>& words) {
    uint64_t* summary = summary_of(leaf_id);
    if (summary == nullptr || words.empty()) {
        return;
    }
    // A word that is still non-zero decides its bucket at once. Only a word
    // that became zero needs the rest of its bucket read (25 words at
    // bins=100000); a leaf has no children to take the answer from.
    // (Re-encoding the leaf's entries instead was slower: one bin_for_value per
    // entry and attribute, on every changed word.)
    const uint64_t* bitmap = bitmap_of(leaf_id);
    if (bitmap == nullptr) {
        // No bitmap (leaves tested from their entries): ask the entries.
        const BFCTLeafStorage& leaf = node_at(leaf_id).leaf;
        // A label-bin attribute is encoded once per owner, not once per word
        // (see or_node_words).
        int cached_owner = -1;
        const uint64_t* cached_bins = nullptr;
        // The answer depends on the (attribute, bucket) only, and `words` is
        // sorted, so the words of one bucket come together: the entries are
        // read once per bucket.
        int last_attr = -1, last_bucket = -1;
        for (uint32_t word_idx : words) {
            int slot = 0, bucket = 0, attr_idx = -1;
            if (!attribute_schema.summary_bucket(word_idx, &slot, &bucket, &attr_idx)) {
                continue;
            }
            if (attr_idx == last_attr && bucket == last_bucket) {
                continue;
            }
            last_attr = attr_idx;
            last_bucket = bucket;
            const uint64_t bit = uint64_t(1) << bucket;
            const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
            const uint64_t* label_bins = nullptr;
            if (spec.kind == BFCTAttrKind::Categorical && spec.label_bins > 0) {
                if (attr_idx != cached_owner) {
                    cached_bins = leaf_label_bin_words(leaf, attr_idx);
                    cached_owner = attr_idx;
                }
                label_bins = cached_bins;
            }
            const bool any = leaf_entries_bucket_any(leaf, attr_idx, bucket, label_bins);
            summary[slot] = any ? (summary[slot] | bit) : (summary[slot] & ~bit);
        }
        // The coarse words of every attribute owning a changed word are
        // rebuilt from the entries (a bit may have to be cleared, and one coarse
        // bit spans several words). `words` is sorted and attributes are laid
        // out in spec order, so each owner comes once. (Recomputing only the
        // coarse bits covering the changed words was tried and was not
        // faster.)
        if (uint64_t* coarse = coarse_of(leaf_id)) {
            int last_owner = -1;
            for (uint32_t word_idx : words) {
                const int attr_idx = attribute_schema.word_owner(word_idx);
                if (attr_idx != last_owner) {
                    coarsen_leaf_entries(leaf, attr_idx, coarse);
                    last_owner = attr_idx;
                }
            }
        }
        return;
    }
    for (uint32_t word_idx : words) {
        int slot = 0, bucket = 0, attr_idx = -1;
        if (!attribute_schema.summary_bucket(word_idx, &slot, &bucket, &attr_idx)) {
            continue;
        }
        const uint64_t bit = uint64_t(1) << bucket;
        bool any = bitmap[word_idx] != 0;
        if (!any) {
            const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
            const int first_word = spec.bit_offset / 64;
            const int begin = first_word + bucket * spec.bucket_words;
            const int end = std::min(
                    begin + spec.bucket_words, first_word + attribute_schema.attr_words(attr_idx));
            for (int b = begin; b < end && !any; ++b) {
                any = bitmap[b] != 0;
            }
        }
        summary[slot] = any ? (summary[slot] | bit) : (summary[slot] & ~bit);
    }
}

void BFCTTree::refresh_internal_summary(idx_t node_id, const std::vector<uint32_t>& words) {
    uint64_t* summary = summary_of(node_id);
    if (summary == nullptr || words.empty()) {
        return;
    }
    // Bucket j of a node holds a bit iff it does in one of its children, and
    // the children's summaries are already up to date (the walk goes up) and
    // contiguous. A word that is still non-zero decides at once.
    const BFCTNodeLinks links = links_at(node_id);
    const uint64_t* bitmap = bitmap_of(node_id);
    const uint64_t* children = summary_of(static_cast<idx_t>(links.first_child));
    const size_t stride = summary_words();
    for (uint32_t word_idx : words) {
        int slot = 0, bucket = 0;
        if (!attribute_schema.summary_bucket(word_idx, &slot, &bucket)) {
            continue;
        }
        const uint64_t bit = uint64_t(1) << bucket;
        bool any = bitmap[word_idx] != 0;
        for (uint32_t child_idx = 0; child_idx < links.child_count && !any; ++child_idx) {
            any = (children[static_cast<size_t>(child_idx) * stride + static_cast<size_t>(slot)] & bit) != 0;
        }
        summary[slot] = any ? (summary[slot] | bit) : (summary[slot] & ~bit);
    }
}


void BFCTTree::refresh_leaf_words(idx_t leaf_id, std::vector<uint32_t>& words) {
    if (words.empty()) {
        return;
    }
    if (leaves_have_no_bitmap()) {
        // No stored words to compare with: every listed word may have
        // changed, and the parent's recomputation (propagate_words_up)
        // drops the ones that did not. Only the summary lives here.
        refresh_leaf_summary(leaf_id, words);
        return;
    }
    const BFCTLeafStorage& leaf = node_at(leaf_id).leaf;
    // Reused across calls, see update_attributes_batch.
    thread_local std::vector<int> numeric_owners;
    thread_local std::vector<uint64_t> value;
    numeric_owners.clear();
    value.assign(words.size(), 0);

    // A label word is the OR of the live entries' labels, read from the
    // inverted lists (or_live_label_words, through the table for label bins).
    // Expanding every entry's labels into rows instead would cost
    // size() * cat_words() words on each update, even one that only touched a
    // numerical word. Only the numerical attributes owning one of the words
    // need their entries encoded; words are sorted and attributes are laid
    // out in spec order, so the owners come out sorted as well.
    int cached_owner = -1;
    const uint64_t* cached_bins = nullptr;
    for (size_t j = 0; j < words.size(); ++j) {
        const uint32_t word = words[j];
        const int attr_idx = attribute_schema.word_owner(word);
        FAISS_THROW_IF_NOT_MSG(attr_idx >= 0, "BFCT bitmap word is outside every attribute");
        const BFCTAttributeSpec& spec = attribute_schema.spec(attr_idx);
        if (spec.kind == BFCTAttrKind::Numerical) {
            if (numeric_owners.empty() || numeric_owners.back() != attr_idx) {
                numeric_owners.push_back(attr_idx);
            }
            continue;
        }
        const uint32_t local = word - static_cast<uint32_t>(spec.bit_offset / 64);
        if (spec.label_bins > 0) {
            // The table is applied once per owner attribute, not once per word.
            if (attr_idx != cached_owner) {
                cached_bins = leaf_label_bin_words(leaf, attr_idx);
                cached_owner = attr_idx;
            }
            value[j] = cached_bins[local];
        } else {
            leaf.or_live_label_words(static_cast<size_t>(spec.value_slot) + local, 1, &value[j]);
        }
    }

    // OR the live entries' bits of each listed numerical word. The words of
    // one entry come in increasing order, so a single cursor walks `words`
    // alongside them.
    if (!numeric_owners.empty()) {
        for (size_t i = 0; i < leaf.size(); ++i) {
            if (leaf.is_deleted(i)) {
                continue;
            }
            size_t j = 0;
            for (int attr_idx : numeric_owners) {
                for_each_leaf_attr_word(
                        attribute_schema, leaf, i, attr_idx, [&](uint32_t word_idx, uint64_t bits) {
                            while (j < words.size() && words[j] < word_idx) {
                                ++j;
                            }
                            if (j < words.size() && words[j] == word_idx) {
                                value[j] |= bits;
                            }
                        });
            }
        }
    }

    uint64_t* bitmap = bitmap_of(leaf_id);
    size_t kept = 0;
    for (size_t j = 0; j < words.size(); ++j) {
        if (bitmap[words[j]] != value[j]) {
            bitmap[words[j]] = value[j];
            words[kept++] = words[j];
        }
    }
    words.resize(kept);
    refresh_leaf_summary(leaf_id, words);
}

void BFCTTree::propagate_words_up(idx_t node_id, std::vector<uint32_t>& words) {
    const size_t stride = bitmap_words();
    const bool entries = leaves_have_no_bitmap();
    // Reused across calls, see update_attributes_batch.
    thread_local std::vector<uint64_t> values;
    idx_t curr = node_at(node_id).parent;
    while (curr != -1 && !words.empty()) {
        const BFCTNodeLinks links = links_at(curr);
        uint64_t* bitmap = bitmap_of(curr);
        // Each word is recomputed as the OR of the children's words. Without
        // leaf entries the children's bitmaps are contiguous, so child c's word
        // w is at children[c * stride + w]. With them, a child is visited
        // once for all the words (or_node_words), so that a leaf child's node
        // record and entries are fetched once, and a label-bin attribute of
        // it is encoded once, not once per word.
        values.assign(words.size(), 0);
        if (entries) {
            for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                or_node_words(static_cast<idx_t>(links.first_child + child_idx), words, values.data());
            }
        } else {
            const uint64_t* children = bitmap_of(static_cast<idx_t>(links.first_child));
            for (size_t j = 0; j < words.size(); ++j) {
                for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                    values[j] |= children[static_cast<size_t>(child_idx) * stride + words[j]];
                }
            }
        }
        size_t kept = 0;
        for (size_t j = 0; j < words.size(); ++j) {
            const uint32_t word_idx = words[j];
            if (values[j] != bitmap[word_idx]) {
                bitmap[word_idx] = values[j];
                words[kept++] = word_idx;
            }
        }
        words.resize(kept);
        refresh_internal_summary(curr, words);
        if (uint64_t* coarse = coarse_of(curr)) {
            attribute_schema.coarsen_words(bitmap, words.data(), words.size(), coarse);
        }
        curr = node_at(curr).parent;
    }
}

} // namespace faiss
