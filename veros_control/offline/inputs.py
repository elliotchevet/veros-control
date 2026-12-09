"""Decode the Gregorian timestamps in processed GLORYS monthly files."""
from datetime import datetime, timedelta

def glorys_timestamp(variable):
    calendar=str(variable.attrs.get('calendar','standard'))
    if calendar not in ('standard','gregorian','proleptic_gregorian'):
        raise ValueError(f'Unsupported GLORYS calendar: {calendar}')
    units=str(variable.attrs['units'])
    unit,epoch=units.split(' since ',1)
    factors={'hours':3600,'days':86400,'seconds':1}
    if unit not in factors:raise ValueError(f'Unsupported GLORYS units: {units}')
    return datetime.fromisoformat(epoch)+timedelta(seconds=float(variable[0])*factors[unit])

# Explicitly approved gaps; any other missing input still fails.
MISSING_MONTHS = ((2015, 11), (2016, 5), (2020, 8))

def gap_neighbors(year, month):
    if (year, month) not in MISSING_MONTHS:
        raise FileNotFoundError(f'Unapproved GLORYS gap: {year}-{month:02d}')
    index = year * 12 + month - 1
    return tuple((i // 12, i % 12 + 1) for i in (index - 1, index + 1))

def gap_intervals(start_year=2000):
    # Missing monthly anchors affect interpolation in both adjacent intervals.
    return [((year-start_year)*360+(month-2)*30,
             (year-start_year)*360+month*30) for year, month in MISSING_MONTHS]
