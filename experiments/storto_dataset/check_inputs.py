"""Audit all teacher inputs, recording missing months without substituting them."""
import importlib.util
import json
from datetime import datetime
from pathlib import Path
import h5netcdf
import numpy as np

root = Path(__file__).resolve().parents[2]
def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

sequence = load('sequence', 'veros_control/setup/global_1deg_control/era5_sequence.py')
inputs = load('inputs', 'veros_control/offline/inputs.py')
assets = Path('/Odyssey/private/e25cheve/veros/veros_assets/global_1deg_realistic')
seq = sequence.ERA5Sequence(assets, 2000, 2021)
files, missing = [], []
for index in range(253):
    year, month = 2000 + index // 12, index % 12 + 1
    path = assets / f'GLORYS12_1deg_{year}{month:02d}_processed.nc'
    if not path.exists():
        inputs.gap_neighbors(year, month)  # Reject any gap not explicitly approved.
        missing.append(str(path))
        continue
    with h5netcdf.File(path) as f:
        stamp = inputs.glorys_timestamp(f['time'])
        assert stamp == datetime(year, month, 1), (path, stamp)
        assert f['thetao'].shape == (1, 40, 160, 360) and f['so'].shape == (1, 40, 160, 360), path
        np.testing.assert_array_equal(f['lon'][:], seq.coordinates[0])
        np.testing.assert_array_equal(f['lat'][:], seq.coordinates[1])
    files.append({'path': str(path), 'size_bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns})
manifest = {'forcing': seq.manifest, 'glorys': files, 'missing': missing,
            'gap_policy': 'interpolate targets; exclude affected examples', 'simulation_years': [2000, 2020], 'excluded_years': [2000],
            'train_years': [2003, 2016], 'validation_years': [2001, 2002, 2017, 2018], 'test_years': [2019, 2020]}
(root / 'experiments/storto_dataset/input_manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps({'validated_glorys_months': len(files), 'missing': missing, 'era5_years': [2000, 2021]}))
