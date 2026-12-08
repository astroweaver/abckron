"""Download a square section of DJA NIRCam mosaics (science and weight images) for the abckron example.

The DJA mosaics (https://dawn-cph.github.io/dja/) are gzip-compressed FITS files on
https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/. A gzip stream cannot be entered in the middle, so each file is
read from its start: the script decompresses the stream as it arrives, keeps the rows and columns of the section,
and closes the connection after the section's last row. Only the section is written to disk, and the download stops
at that row, so a section in the lower part of a mosaic (small y) needs a smaller part of the file. The log gives
the megabytes downloaded per file.

Example (the section used in examples/primer_uds; 4.9 GB downloaded, 0.9 GB written):

    python get_dja_cutout.py --root primer-uds-grizli-v7.0 --bands f277w f356w f444w \\
        --ra 34.38770 --dec -5.25977 --size 6144 --out data/cutouts

Writes <out>/<root>-<band>_{sci,wht}.fits (float32) with the WCS of the section, the original BUNIT, PHOTFNU and ZP
keywords, and the section origin in the mosaic (CUTX0, CUTY0, zero-based).
"""
from __future__ import annotations

import argparse
import logging
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

log = logging.getLogger("get_dja_cutout")
BASE_URL = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7"
KEEP_KEYS = ("BUNIT", "PHOTFNU", "PHOTFLAM", "PHOTPLAM", "FILTER", "ZP", "EXPTIME", "NDRIZIM")
BLOCK = 2880                  # FITS block size (bytes)
DTYPES = {-32: ">f4", -64: ">f8", 8: ">u1", 16: ">i2", 32: ">i4"}


class GzipStream:
    """Decompressed bytes of a gzip file read over HTTP, in order, without storing the file."""

    def __init__(self, url: str, chunk: int = 1 << 20) -> None:
        self.response = urllib.request.urlopen(url, timeout=120)
        self.inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.chunk = chunk
        self.buffer = bytearray()
        self.compressed_bytes = 0

    def _more(self) -> None:
        data = self.response.read(self.chunk)
        if not data:
            raise EOFError("the gzip stream ended before the section was read")
        self.compressed_bytes += len(data)
        self.buffer += self.inflate.decompress(data)

    def read(self, n: int) -> bytes:
        while len(self.buffer) < n:
            self._more()
        out = bytes(self.buffer[:n])
        del self.buffer[:n]
        return out

    def skip(self, n: int) -> None:
        while n > 0:
            if not self.buffer:
                self._more()
            k = min(n, len(self.buffer))
            del self.buffer[:k]
            n -= k

    def close(self) -> None:
        self.response.close()


def read_header(stream: GzipStream) -> fits.Header:
    """The primary header: 2880-byte blocks up to the END card."""
    raw = b""
    while True:
        block = stream.read(BLOCK)
        raw += block
        if any(block[i:i + 80].rstrip() == b"END" for i in range(0, BLOCK, 80)):
            return fits.Header.fromstring(raw.decode("ascii"))


def stream_section(url: str, center: SkyCoord, size: int) -> tuple[np.ndarray, fits.Header, int, int, float]:
    """Section of size x size pixels centered on `center` from the gzip-compressed FITS image at `url`.

    Returns:
        (data as float32, primary header of the mosaic, x0, y0 of the section, megabytes downloaded).
    """
    stream = GzipStream(url)
    try:
        hdr = read_header(stream)
        if hdr["NAXIS"] != 2 or "BSCALE" in hdr or "BZERO" in hdr:
            raise ValueError(f"{url}: expected an unscaled 2-D primary image")
        nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        dtype = np.dtype(DTYPES[int(hdr["BITPIX"])])
        x, y = WCS(hdr).celestial.world_to_pixel(center)
        x0, y0 = round(float(x)) - size // 2, round(float(y)) - size // 2
        if x0 < 0 or y0 < 0 or x0 + size > nx or y0 + size > ny:
            raise ValueError(f"the section {x0}:{x0 + size}, {y0}:{y0 + size} leaves the mosaic ({nx} x {ny})")
        row = nx * dtype.itemsize
        stream.skip(y0 * row)
        data = np.empty((size, size), np.float32)
        for j in range(size):
            data[j] = np.frombuffer(stream.read(row), dtype)[x0:x0 + size]
        return data, hdr, x0, y0, stream.compressed_bytes / 1e6
    finally:
        stream.close()


def write_section(dest: Path, data: np.ndarray, hdr: fits.Header, x0: int, y0: int, source_name: str) -> None:
    size = data.shape[0]
    out = fits.PrimaryHDU(data, header=WCS(hdr).celestial[y0:y0 + size, x0:x0 + size].to_header())
    for k in KEEP_KEYS:
        if k in hdr:
            out.header[k] = hdr[k]
    out.header["CUTX0"], out.header["CUTY0"] = x0, y0
    out.header["SOURCE"] = source_name
    out.writeto(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="mosaic root, e.g. primer-uds-grizli-v7.0")
    ap.add_argument("--bands", nargs="+", required=True, help="filters, e.g. f277w f356w f444w")
    ap.add_argument("--ra", type=float, required=True, help="section center (deg)")
    ap.add_argument("--dec", type=float, required=True, help="section center (deg)")
    ap.add_argument("--size", type=int, default=6144, help="section side in mosaic pixels")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    center = SkyCoord(args.ra, args.dec, unit="deg")
    t0, total = time.time(), 0.0
    for band in args.bands:
        for kind in ("sci", "wht"):
            dest = args.out / f"{args.root}-{band}_{kind}.fits"
            if dest.exists():
                log.info("%s exists", dest.name)
                continue
            name = f"{args.root}-{band}-clear_drc_{kind}.fits.gz"
            data, hdr, x0, y0, mb = stream_section(f"{BASE_URL}/{name}", center, args.size)
            write_section(dest, data, hdr, x0, y0, name)
            total += mb
            log.info("%s: section origin (%d, %d), %.3f of the pixels nonzero, %.0f MB downloaded (%.0f s)",
                     dest.name, x0, y0, np.mean(data != 0), mb, time.time() - t0)
    log.info("done in %.0f s, %.0f MB downloaded", time.time() - t0, total)


if __name__ == "__main__":
    main()
