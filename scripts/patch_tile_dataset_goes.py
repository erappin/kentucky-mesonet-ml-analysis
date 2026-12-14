#!/usr/bin/env python3
"""
patch_tile_dataset_goes.py - Part B 5d: add GOES covariate channels to
TileDataset behind a flag, mirroring the HRRR pathway exactly (lazy per-worker
zarr open, timestep LRU, dead-channels-on-missing-hour, pickle handling).

Adds to src/data/tile_dataset.py:
  * TileDatasetConfig.use_goes / .mask_goes flags
  * TileDataset(..., goes_zarr=...) constructor arg + metadata/norm block
  * _goes_timestep / _goes_tile (LRU-cached reads of swdn_proxy, cod, validity)
  * three channels appended in _build_x after the HRRR block:
      normalized swdn_proxy, normalized log1p(cod), validity in {0,1}
    (mask_goes zeroes them: the A/B baseline arm keeps identical channel
     count, the Part A mask_hrrr precedent)
  * __getstate__/__setstate__ entries for the new handle/cache

Run from the repo root (idempotent-guarded, writes a .bak first):
    python scripts/patch_tile_dataset_goes.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

TARGET = Path("src/data/tile_dataset.py")


def sub(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    assert n == 1, f"[{tag}] anchor found {n} times (expected 1); server file " \
                   f"differs from the patched baseline -- do not force."
    return src.replace(old, new)


def main() -> int:
    src = TARGET.read_text()
    if "use_goes" in src:
        print("already patched (use_goes present); nothing to do")
        return 0
    shutil.copy2(TARGET, TARGET.with_suffix(".py.bak"))

    # 1 -- config flags
    src = sub(src,
        '    use_hrrr: bool = False                  # add HRRR covariate channels\n'
        '    mask_hrrr: bool = False                 # zero HRRR channels (validation-vs-HRRR guard, \u00a73.2/\u00a79.2)\n',
        '    use_hrrr: bool = False                  # add HRRR covariate channels\n'
        '    mask_hrrr: bool = False                 # zero HRRR channels (validation-vs-HRRR guard, \u00a73.2/\u00a79.2)\n'
        '    use_goes: bool = False                  # add GOES channels (swdn_proxy, cod, validity)\n'
        '    mask_goes: bool = False                 # zero GOES channels (A/B baseline arm)\n',
        "config")

    # 2 -- constructor arg
    src = sub(src,
        '        hrrr_zarr: str | Path | None = None,  # data/cache/hrrr/covariate_hrrr.zarr\n'
        '    ):\n',
        '        hrrr_zarr: str | Path | None = None,  # data/cache/hrrr/covariate_hrrr.zarr\n'
        '        goes_zarr: str | Path | None = None,  # data/cache/covariate_goes.zarr\n'
        '    ):\n',
        "ctor-arg")

    # 3 -- metadata/norm block after the HRRR block
    src = sub(src,
        '            log.info("HRRR covariates enabled: %d fields, %d hours in cube.",\n'
        '                     len(self.hrrr_fields), n_t)\n',
        '            log.info("HRRR covariates enabled: %d fields, %d hours in cube.",\n'
        '                     len(self.hrrr_fields), n_t)\n'
        '\n'
        '        # --- GOES covariate cube metadata (5d; mirrors the HRRR block) ---\n'
        '        self._goes_path = None\n'
        '        self._goes = None                  # opened lazily inside each worker\n'
        '        self._goes_cache = OrderedDict()\n'
        '        self._goes_cache_max = 8\n'
        '        self.goes_fields = ["swdn_proxy", "cod"]\n'
        '        if cfg.use_goes and goes_zarr is not None:\n'
        '            import zarr as _z2\n'
        '            self._goes_path = str(goes_zarr)\n'
        '            _g2 = _z2.open(self._goes_path, mode="r")\n'
        '            self._goes_times = _decode_zarr_time(_g2["time"])\n'
        '            self._goes_tset = {np.datetime64(t, "ns"): i\n'
        '                               for i, t in enumerate(self._goes_times)}\n'
        '            self._goes_norm = {}\n'
        '            n_t2 = len(self._goes_times)\n'
        '            samp2 = np.linspace(0, n_t2 - 1, min(n_t2, 48)).astype(int)\n'
        '            for f in self.goes_fields:\n'
        '                vals = np.asarray(_g2[f][samp2]).astype(np.float64)\n'
        '                if f == "cod":\n'
        '                    vals = np.log1p(np.clip(vals, 0.0, None))\n'
        '                self._goes_norm[f] = (float(np.nanmean(vals)),\n'
        '                                      float(np.nanstd(vals) + 1e-6))\n'
        '            log.info("GOES covariates enabled: %s + validity, %d hours in cube.",\n'
        '                     self.goes_fields, n_t2)\n',
        "ctor-block")

    # 4 -- pickle: drop handle/cache, rebuild per worker
    src = sub(src,
        '                "_hrrr", "_hrrr_cache", "sta_xy", "sta_elev"}\n',
        '                "_hrrr", "_hrrr_cache", "_goes", "_goes_cache",\n'
        '                "sta_xy", "sta_elev"}\n',
        "getstate")
    src = sub(src,
        '        self._hrrr = None\n'
        '        self._hrrr_cache = OrderedDict()\n',
        '        self._hrrr = None\n'
        '        self._hrrr_cache = OrderedDict()\n'
        '        self._goes = None\n'
        '        self._goes_cache = OrderedDict()\n',
        "setstate")

    # 5 -- reader methods, appended after _hrrr_tile's parent class methods.
    #      Anchor on the _hrrr_timestep docstring-adjacent def line for locality.
    src = sub(src,
        '    def _hrrr_tile(self, t, r0, r1, c0, c1, Hh, Ww):\n',
        '''    @property
    def goes(self):
        if self._goes is None and self._goes_path is not None:
            import zarr as _z2
            self._goes = _z2.open(self._goes_path, mode="r")
        return self._goes

    def _goes_timestep(self, ti):
        """{field: full-grid float32} + validity for GOES time index ti (LRU)."""
        cache = self._goes_cache
        if ti in cache:
            cache.move_to_end(ti)
            return cache[ti]
        g = self.goes
        out = {f: np.asarray(g[f][ti]).astype(np.float32)
               for f in self.goes_fields}
        out["_valid"] = np.asarray(g["swdn_proxy_valid"][ti]).astype(np.float32)
        cache[ti] = out
        while len(cache) > self._goes_cache_max:
            cache.popitem(last=False)
        return out

    def _goes_tile(self, t, r0, r1, c0, c1, Hh, Ww):
        """Three tiles: z-scored swdn_proxy, z-scored log1p(cod), validity.

        Missing hour or missing pixels -> zeros with validity 0 (dead
        channels, constant channel count; the model reads validity)."""
        zeros = [np.zeros((Hh, Ww), np.float32) for _ in range(3)]
        if self._goes_path is None:
            return zeros
        ti = self._goes_tset.get(np.datetime64(t, "ns"))
        if ti is None:
            return zeros
        fields = self._goes_timestep(ti)
        out = []
        for f in self.goes_fields:
            a = fields[f][r0:r1, c0:c1].astype(np.float32)
            if f == "cod":
                a = np.log1p(np.clip(a, 0.0, None))
            m, s = self._goes_norm[f]
            a = (a - m) / s
            out.append(np.nan_to_num(a, nan=0.0))
        out.append(fields["_valid"][r0:r1, c0:c1].astype(np.float32))
        return out

    def _hrrr_tile(self, t, r0, r1, c0, c1, Hh, Ww):
''',
        "methods")

    # 6 -- channel assembly in _build_x, after the HRRR block
    src = sub(src,
        '            chans.extend(hrrr_chans)\n'
        '            chans.append(idw_resid)\n'
        '\n'
        '        return np.stack(chans, 0)\n',
        '            chans.extend(hrrr_chans)\n'
        '            chans.append(idw_resid)\n'
        '\n'
        '        # --- GOES covariate channels (5d): proxy, cod, validity ---\n'
        '        if self.cfg.use_goes:\n'
        '            goes_chans = self._goes_tile(t, r0, r1, c0, c1, Hh, Ww)\n'
        '            if self.cfg.mask_goes:\n'
        '                goes_chans = [np.zeros((Hh, Ww), np.float32)\n'
        '                              for _ in goes_chans]\n'
        '            chans.extend(goes_chans)\n'
        '\n'
        '        return np.stack(chans, 0)\n',
        "build-x")

    TARGET.write_text(src)
    import py_compile
    py_compile.compile(str(TARGET), doraise=True)
    print(f"patched {TARGET} (backup at {TARGET}.bak); "
          f"channel count with use_goes: 23 + 3 = 26")
    return 0


if __name__ == "__main__":
    sys.exit(main())
