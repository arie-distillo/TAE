import logging
import lancedb
import pyarrow as pa
from config import settings

logger = logging.getLogger("TAE.VectorDB")

class TacticalDatabase:
    """
    LanceDB wrapper for the TAE theater index.

    Schema stores one record per TILE (not per frame). Each record includes:
    - CLIP vector for semantic search
    - Tile provenance (parent frame path + pixel offsets)
    - Tile ground footprint (4 WGS84 corners via bilinear interpolation)
    - Sensor metadata (altitude, gimbal yaw, GSD)
    """

    def __init__(self, lancedb_path: str | None = None):
        # lancedb_path is None on cold start; reconnect() is called once the
        # active mission is known. Using a temp placeholder avoids errors if
        # any code path calls initialize_table() before reconnect().
        path = lancedb_path or str(settings.DATA_DIR)
        self.db         = lancedb.connect(path)
        self.table_name = "theater_index"
        self.table      = None
        # Frame rows by parent_path, without vectors: read from the table once, then
        # kept up to date by the writes below.  The stream looks up one frame per
        # detection and ingestion asks "already indexed?" per frame; both used to
        # read the whole table each time, so every frame cost more than the last.
        self._by_parent: dict[str, list[dict]] | None = None

    def reconnect(self, lancedb_path: str) -> None:
        """Switch to a different mission's LanceDB directory."""
        self.db    = lancedb.connect(lancedb_path)
        self.table = None
        self._by_parent = None

    def initialize_table(self, vector_dim: int = 512) -> None:
        schema = pa.schema([
            # Embedding
            pa.field("vector",       pa.list_(pa.float32(), vector_dim)),

            # Tile provenance
            pa.field("image_path",   pa.string()),   # synthetic label (display only)
            pa.field("parent_path",  pa.string()),   # path to the original full frame
            pa.field("tile_x",       pa.int32()),    # tile top-left x in parent pixels
            pa.field("tile_y",       pa.int32()),    # tile top-left y in parent pixels
            pa.field("tile_w",       pa.int32()),    # tile width in pixels
            pa.field("tile_h",       pa.int32()),    # tile height in pixels

            # Frame-level GPS (drone position, not tile centre)
            pa.field("lat",          pa.float64()),
            pa.field("lon",          pa.float64()),
            pa.field("alt_m",        pa.float32()),
            pa.field("gimbal_yaw",   pa.float32()),

            # Tile ground footprint (bilinear interpolation of frame footprint)
            pa.field("gsd_cm_px",    pa.float32()),
            pa.field("fp_nw_lat",    pa.float64()),
            pa.field("fp_nw_lon",    pa.float64()),
            pa.field("fp_ne_lat",    pa.float64()),
            pa.field("fp_ne_lon",    pa.float64()),
            pa.field("fp_se_lat",    pa.float64()),
            pa.field("fp_se_lon",    pa.float64()),
            pa.field("fp_sw_lat",    pa.float64()),
            pa.field("fp_sw_lon",    pa.float64()),
        ])

        if self.table_name not in self.db.table_names():
            self.table = self.db.create_table(self.table_name, schema=schema)
        else:
            self.table = self.db.open_table(self.table_name)
        self._by_parent = None              # reloaded on the next lookup

    def add_observation(
        self,
        vector,
        tile_path:      str,
        telemetry:      dict,
        tile_footprint: dict,
        tile_x: int,
        tile_y: int,
        tile_w: int,
        tile_h: int,
    ) -> None:
        """
        Writes one tile record to the index.

        Parameters
        ----------
        vector          : CLIP embedding (numpy array or list)
        tile_path       : path to the tile image file (used by VLM)
        telemetry       : dict from pose_metadata.json (frame-level)
        tile_footprint  : dict from SpatialEngine.compute_tile_footprint()
        tile_x, tile_y  : tile top-left corner in parent frame pixels
        tile_w, tile_h  : tile dimensions in pixels
        """
        self._add_one([{
            "vector":      vector.tolist() if hasattr(vector, 'tolist') else vector,
            "image_path":  str(tile_path),
            "parent_path": str(telemetry['full_path']),
            "tile_x":      int(tile_x),
            "tile_y":      int(tile_y),
            "tile_w":      int(tile_w),
            "tile_h":      int(tile_h),
            "lat":         float(telemetry['lat']),
            "lon":         float(telemetry['lon']),
            "alt_m":       float(telemetry['z']),
            "gimbal_yaw":  float(telemetry.get('gimbal_yaw', 0.0)),
            "gsd_cm_px":   float(tile_footprint['gsd_cm_px']),
            "fp_nw_lat":   float(tile_footprint['nw'][0]),
            "fp_nw_lon":   float(tile_footprint['nw'][1]),
            "fp_ne_lat":   float(tile_footprint['ne'][0]),
            "fp_ne_lon":   float(tile_footprint['ne'][1]),
            "fp_se_lat":   float(tile_footprint['se'][0]),
            "fp_se_lon":   float(tile_footprint['se'][1]),
            "fp_sw_lat":   float(tile_footprint['sw'][0]),
            "fp_sw_lon":   float(tile_footprint['sw'][1]),
        }])

    def add_observations_batch(self, rows: list[dict]) -> None:
        """Write all tile rows for one frame in a single LanceDB call."""
        if rows:
            self.table.add(rows)
            self._cache_rows(rows)

    def _add_one(self, rows: list[dict]) -> None:
        self.table.add(rows)
        self._cache_rows(rows)

    # ── frame cache ───────────────────────────────────────────────────────────
    def _load_cache(self) -> dict[str, list[dict]]:
        if self._by_parent is None:
            by: dict[str, list[dict]] = {}
            if self.table is not None:
                try:
                    df = self.table.to_pandas().drop(columns=["vector"], errors="ignore")
                    for r in df.to_dict(orient="records"):
                        by.setdefault(r["parent_path"], []).append(r)
                except Exception as e:
                    logger.error("frame cache load failed: %s", e)
            self._by_parent = by
        return self._by_parent

    def _cache_rows(self, rows: list[dict]) -> None:
        if self._by_parent is None:
            return                      # not loaded yet: the first load reads these rows
        for r in rows:
            r = {k: v for k, v in r.items() if k != "vector"}
            self._by_parent.setdefault(r["parent_path"], []).append(r)

    def compact(self) -> None:
        """Merge the small fragments a stream leaves (one per appended frame)."""
        if self.table is not None:
            try:
                self.table.optimize()
            except Exception as e:
                logger.debug("compact skipped: %s", e)

    def indexed_parents(self) -> set[str]:
        """Frames already in the index (no table read after the first call)."""
        return set(self._load_cache())

    def is_indexed(self, parent_path: str) -> bool:
        return parent_path in self._load_cache()

    def semantic_search(
        self,
        query_vector,
        limit: int = 5,
        frames_to_return: int = 0,   # 0 = return all up to limit
    ) -> list:
        """
        ANN search returning at most one tile per unique parent frame.

        Parameters
        ----------
        limit           : number of ANN candidates to fetch from LanceDB
        frames_to_return: max unique parent frames to keep (0 = unlimited)
        """
        raw = self.table.search(query_vector).limit(limit).to_list()
        if not frames_to_return:
            return raw
        seen: set[str] = set()
        diverse: list[dict] = []
        for row in raw:
            parent = row.get("parent_path", "")
            if parent not in seen:
                seen.add(parent)
                diverse.append(row)
            if len(diverse) >= frames_to_return:
                break
        return diverse

    def row_count(self) -> int:
        if self.table is None:
            return 0
        return self.table.count_rows()
    

    def get_all_tiles(self) -> list[dict]:
        """Return all tile records as dicts — used by detection_pipeline Stage 1."""
        if self.table is None:
            return []
        try:
            return self.table.to_pandas().to_dict(orient="records")
        except Exception as e:
            logger.error("get_all_tiles failed: %s", e)
            return []

    def get_tiles_for_frame(self, parent_path: str) -> list[dict]:
        """
        Return tile records for a single frame, matched by parent_path.
        Used by the per-frame streaming detection path so the detector operates
        on one frame's tiles at a time rather than the entire accumulated index.
        """
        if self.table is None:
            return []
        return [dict(r) for r in self._load_cache().get(parent_path, [])]