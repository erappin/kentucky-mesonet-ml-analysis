# Storage layout — 12× 7.68 TB Samsung PM9A3 NVMe

The Eland Pro ships with twelve enterprise NVMe drives and a 16-port
RAID card. This document is **a recommendation, not a prescription** —
your sysadmin should make the final call. But the choices below have
been validated on similar boxes for ML training workloads.

## TL;DR

- **2 drives** in **RAID 1** for the boot/OS volume (~7.7 TB usable)
- **10 drives** in **RAID 10** for the data volume (~38 TB usable, 5-drive failure tolerance with 2-drive worst case)
- No hot spares — replace from the spares closet when one fails

Total addressable: ~46 TB. Raw capacity: 92 TB. The "wasted" half buys
you (a) striping speed across 5 mirror pairs, (b) instant rebuilds on
single-drive failure, and (c) zero-tuning durability that matches what
the M4 had via Time Machine.

If you'd rather trade some performance for more capacity, use **ZFS
RAIDZ2** across all 12 drives — you get ~76 TB usable and survive any
two-drive failure, at the cost of ~30% slower writes for our specific
workload (lots of small Zarr chunk writes during inference).

## Why not RAID 0?

12-drive RAID 0 gives you 92 TB and roughly the best possible
throughput on paper. **Don't do this.** Mean time between failures
for an array of 12 enterprise NVMe drives is on the order of months,
and a single drive failure loses the whole array. The 24+ hours of
covariate fetch and model training in this pipeline are not worth
re-running because a single drive popped.

## Why RAID 10 over RAIDZ2 / RAID 6?

| Property | RAID 10 (HW) | ZFS RAIDZ2 | RAID 6 (HW) |
|---|---|---|---|
| Sequential read  | ~12 GB/s | ~10 GB/s | ~9 GB/s |
| Sequential write | ~6 GB/s  | ~4 GB/s  | ~3 GB/s |
| Random 4K write  | excellent | good    | poor    |
| Rebuild time, single failure | minutes | hours | hours (high failure risk during rebuild) |
| Usable capacity, 12 drives  | 46 TB | 76 TB | 76 TB |
| Snapshot/COW    | no        | **yes** | no      |

Our workload is dominated by:
- training data reads (sequential, large blocks → all options fine)
- Zarr chunk writes during inference (random 4K-aligned → RAID 10 wins)
- model checkpoint writes (sequential, large → all options fine)

If you want ZFS snapshots for between-experiment rollback, use RAIDZ2;
the throughput is still enough to keep both A6000s fed.

## Suggested partition map (RAID 10 path)

```
/                       30 GB    ext4    on the RAID 1 OS volume
/var                    50 GB    ext4    "
/home                   200 GB   ext4    "
swap                    16 GB            (1024 GB RAM, swap is mostly insurance)
free on OS volume       ~7.4 TB          for /tmp, OS-level scratch

/data                   38 TB    ext4    on the RAID 10 data volume
├── mesonet/                              KYmesDATAnew + satellite caches (~5 TB)
├── scratch/                              Tile cache, intermediate Zarr (~10 TB)
├── outputs/                              Final analysis Zarr, reports, logs (~3 TB)
├── checkpoints/                          Trained model weights (~50 GB)
└── ... headroom                          ~20 TB free
```

## Filesystem and mount options

For `ext4` on the data volume:

```
/dev/md0    /data    ext4   defaults,noatime,nodiratime,discard   0 2
```

- `noatime,nodiratime` — eliminates a write per read (huge for the
  Zarr chunk traversal during inference).
- `discard` — enables online TRIM on the NVMe.

For `xfs` (alternative; slightly better large-file throughput):

```
/dev/md0    /data    xfs    defaults,noatime,inode64,allocsize=16m  0 2
```

## RAID stripe and Zarr chunk alignment

The default RAID 10 stripe on the System76 card is 256 KB. The
pipeline's Zarr chunking is configured in `config/config_linux.yaml`:

```yaml
storage:
  zarr_chunk_mb: 4         # = 16 stripes per chunk
```

This is a multiple of the stripe and large enough to make the
filesystem's write coalescing effective. If you change the RAID stripe
to 1 MB (common alternative), bump `zarr_chunk_mb` to 16.

## Backup / off-host copy

The Eland Pro has no automatic off-host replication. For an academic
project the simplest plan is:

  - **Code + configs**: committed to git, pushed to a hosted remote
    (GitHub Enterprise, GitLab, etc.). The whole project is well under
    100 MB without the data caches.
  - **Trained checkpoints** (~10 GB total per full run): rsync to a
    departmental NAS or S3 after each training cycle.
  - **Raw mesonet CSVs**: already mirrored upstream at the KY Mesonet
    archive — no need to back them up.
  - **Derived covariate caches** (GOES, MRMS, HRRR — multi-TB): treat
    as reproducible. If you lose them, re-fetch overnight.
  - **Final analysis Zarr**: rsync to NAS or S3 monthly.

## How to verify the storage is set up right

After the OS install and array build, run:

```bash
# Throughput test — should hit 5-10 GB/s sequential on RAID 10
fio --name=seqread --filename=/data/test.bin --rw=read --bs=1M \
    --size=10G --iodepth=32 --runtime=30 --group_reporting

# Random 4K IOPS — should be > 500k on this hardware
fio --name=randrw --filename=/data/test.bin --rw=randwrite --bs=4k \
    --size=10G --iodepth=64 --runtime=30 --group_reporting

# Cleanup
rm /data/test.bin
```

If the random-write IOPS is below 200k, the stripe is misaligned or
TRIM isn't running. Check `mount | grep /data` for the `discard` option.
