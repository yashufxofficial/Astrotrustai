from io import StringIO
from typing import Optional
import pandas as pd
import requests

from core.data_loader import clean_exoplanet_dataframe

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"


def fetch_planet_from_nasa_tap(planet_name: str, timeout: int = 15) -> Optional[pd.DataFrame]:
    """Query NASA Exoplanet Archive TAP API live (100% free, no API key required)."""
    safe_name = planet_name.replace("'", "''").strip()
    if not safe_name:
        return None
    query = (
        "select pl_name,hostname,ra,dec,pl_rade,pl_radeerr1,pl_radeerr2,pl_radelim,pl_radestr,"
        "pl_bmasse,pl_bmasseerr1,pl_bmasseerr2,pl_masselim,pl_orbper,pl_refname "
        f"from ps where lower(pl_name) like lower('%{safe_name}%') or lower(hostname) like lower('%{safe_name}%')"
    )
    resp = requests.get(NASA_TAP_URL, params={"query": query, "format": "csv"}, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    if df.empty:
        return None
    return clean_exoplanet_dataframe(df)


def fetch_gaia_cone_search(ra: float, dec: float, radius_arcsec: float = 10.0, timeout: int = 15) -> Optional[pd.DataFrame]:
    """Query ESA Gaia DR3 TAP cone search live (100% free, no API key required)."""
    radius_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 10 source_id, ra, dec, parallax, parallax_error, pmra, pmdec, "
        "phot_g_mean_mag, bp_rp, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS separation_arcsec "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f})) "
        "ORDER BY separation_arcsec ASC"
    )
    resp = requests.post(
        GAIA_TAP_URL,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=timeout,
    )
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    return None if df.empty else df
