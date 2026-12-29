use std::collections::HashMap;
use std::slice;

/// Fast Rust BPE encoder over UTF-8 byte slices.
///
/// `merges_flat` contains pairs [left_0, right_0, new_id_0, left_1, right_1, new_id_1, ...]
/// in merge priority order (length = num_merges * 3).
/// Writes resulting token IDs into `out_buf` (up to `out_cap`) and returns the token count.
#[no_mangle]
pub extern "C" fn tinybpe_encode(
    bytes_ptr: *const u8,
    bytes_len: usize,
    merges_ptr: *const u32,
    num_merges: usize,
    out_ptr: *mut u32,
    out_cap: usize,
) -> usize {
    if bytes_ptr.is_null() || out_ptr.is_null() || bytes_len == 0 {
        return 0;
    }
    let input = unsafe { slice::from_raw_parts(bytes_ptr, bytes_len) };
    let merges = if num_merges > 0 && !merges_ptr.is_null() {
        unsafe { slice::from_raw_parts(merges_ptr, num_merges * 3) }
    } else {
        &[]
    };

    let mut rank_map: HashMap<(u32, u32), (usize, u32)> = HashMap::with_capacity(num_merges * 2);
    for m in 0..num_merges {
        let base = m * 3;
        rank_map.insert((merges[base], merges[base + 1]), (m, merges[base + 2]));
    }

    let mut ids: Vec<u32> = input.iter().map(|&b| b as u32).collect();
    if ids.len() >= 2 && !rank_map.is_empty() {
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_new = 0u32;

            for win in ids.windows(2) {
                if let Some(&(rank, new_id)) = rank_map.get(&(win[0], win[1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = (win[0], win[1]);
                        best_new = new_id;
                    }
                }
            }

            if best_rank == usize::MAX {
                break;
            }

            let mut next_ids: Vec<u32> = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next_ids.push(best_new);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = next_ids;
            if ids.len() < 2 {
                break;
            }
        }
    }

    let n = ids.len().min(out_cap);
    let out = unsafe { slice::from_raw_parts_mut(out_ptr, out_cap) };
    out[..n].copy_from_slice(&ids[..n]);
    ids.len()
}
