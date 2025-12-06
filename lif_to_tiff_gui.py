#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LIF → TIFF Dönüştürücü (PySide6) + Kademeli Auto & Canlı Önizleme

pip install PySide6 numpy tifffile aicsimageio readlif
"""

import os, re, sys, json, traceback
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import numpy as np
import tifffile as tiff

from PySide6.QtCore import Qt, QThread, Signal, Slot, QSize
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QPushButton, QLineEdit, QLabel, QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QTextEdit, QProgressBar, QSizePolicy
)
from PySide6.QtGui import QPalette, QColor, QShortcut, QKeySequence, QImage, QPixmap

# ---------- yardımcılar ----------
def safe_mkdir(p: str): os.makedirs(p, exist_ok=True)
def sanitize(s: str) -> str: return re.sub(r"[^\w\-]+", "_", s)

def parse_channel_filter(ch_filter: Optional[str], ch_names: List[str]) -> Optional[List[int]]:
    if not ch_filter: return None
    wanted=[]
    for token in [x.strip() for x in ch_filter.split(",") if x.strip()]:
        if token.isdigit():
            wanted.append(int(token))
        else:
            for i, nm in enumerate(ch_names):
                if token.lower() in str(nm).lower():
                    wanted.append(i)
    wanted = sorted(set(i for i in wanted if i >= 0))
    return wanted if wanted else None

def percentile_norm(a: np.ndarray, low: float, high: float, gamma: float) -> np.ndarray:
    a = a.astype(np.float32, copy=False)
    lo, hi = np.percentile(a, [low, high])
    if hi <= lo: 
        out = np.zeros_like(a, dtype=np.float32)
    else:
        out = (a - lo) / (hi - lo)
    out = np.clip(out, 0, 1)
    if gamma and gamma != 1.0:
        out = out ** gamma
    return out

def norm_for_dtype(arr: np.ndarray, dtype: str, use_autoscale: bool,
                   use_prc: bool=False, prc_low: float=1.0, prc_high: float=99.8,
                   gamma: float=1.0) -> np.ndarray:
    if dtype not in ("uint16","uint8"):
        return arr
    a = arr.astype(np.float32, copy=False)
    if use_autoscale:
        if use_prc:
            lo, hi = np.percentile(a, [prc_low, prc_high])
        else:
            lo, hi = float(a.min()), float(a.max())
        if hi <= lo:
            a = np.zeros_like(a, dtype=np.float32)
        else:
            a = (a - lo) / (hi - lo)
    a = np.clip(a, 0, 1)
    if gamma and gamma != 1.0:
        a = a ** gamma
    if dtype == "uint16":
        return np.clip(a * 65535 + 0.5, 0, 65535).astype(np.uint16)
    else:
        return np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)

# ---------- veri yapıları ----------
@dataclass
class SeriesInfo:
    index: int
    name: str
    T: int; C: int; Z: int; Y: int; X: int
    channel_names: List[str]

@dataclass
class ProbeResult:
    backend: str              # "readlif" | "aics"
    series: List[SeriesInfo]

# ---------- metadata probing ----------
class ProbeWorker(QThread):
    ok = Signal(object)     # ProbeResult
    err = Signal(str)

    def __init__(self, lif_path: str):
        super().__init__()
        self.lif_path = lif_path

    def run(self):
        readlif_err = None
        aics_err = None

        try:
            # önce readlif
            try:
                import readlif
                r = readlif.Reader(self.lif_path)
                ser_list = list(r.getSeries())
                series: List[SeriesInfo] = []
                for si, s in enumerate(ser_list):
                    sizes = getattr(s, "sizes", {}) or {}
                    T = int(sizes.get("t", 1)); C = int(sizes.get("c", 1)); Z = int(sizes.get("z", 1))
                    Y = int(sizes.get("y", 0)); X = int(sizes.get("x", 0))
                    chn=[]
                    for ci in range(C):
                        nm=None
                        for meth in ("getChannelName","get_channel_name","channelName"):
                            if hasattr(s, meth):
                                try: nm = getattr(s,meth)(ci); break
                                except Exception: pass
                        chn.append(nm if nm else f"C{ci}")
                    name = getattr(s, "name", f"Series{si}")
                    series.append(SeriesInfo(si, str(name), T,C,Z,Y,X, chn))
                if series:
                    self.ok.emit(ProbeResult(backend="readlif", series=series))
                    return
            except Exception as e:
                readlif_err = str(e)

            # sonra aicsimageio
            try:
                from aicsimageio import AICSImage
                try:
                    from aicsimageio.readers import ReadlifReader
                    img = AICSImage(self.lif_path, reader=ReadlifReader)
                except Exception:
                    img = AICSImage(self.lif_path)

                series: List[SeriesInfo] = []
                for si, s in enumerate(img.scenes):
                    img.set_scene(s)
                    dask_arr = img.get_image_dask_data("TCZYX")
                    T,C,Z,Y,X = map(int, dask_arr.shape)
                    try:
                        chn = list(img.get_channel_names())
                        if not chn or len(chn)!=C: chn=[f"C{i}" for i in range(C)]
                    except Exception:
                        chn=[f"C{i}" for i in range(C)]
                    series.append(SeriesInfo(si, str(s), T,C,Z,Y,X, chn))
                if series:
                    self.ok.emit(ProbeResult(backend="aics", series=series))
                    return
            except Exception as e:
                aics_err = str(e)

            # Her iki yöntem de başarısız
            err_msg = "LIF dosyası okunamadı!\n\n"
            if readlif_err:
                err_msg += f"readlif hatası: {readlif_err}\n\n"
            if aics_err:
                err_msg += f"aicsimageio hatası: {aics_err}\n\n"
            err_msg += "Çözüm: pip install readlif aicsimageio"
            self.err.emit(err_msg)
        except Exception as e:
            self.err.emit(f"Beklenmeyen hata: {str(e)}\n{traceback.format_exc()}")

# ---------- export yardımcıları ----------
def _lif_root_and_map(out_dir: str, lif_path: str, selected_rows: List[int], probe: ProbeResult) -> Tuple[str, Dict[int,str], str, List[dict]]:
    lif_stem = os.path.splitext(os.path.basename(lif_path))[0]
    base_root = os.path.join(out_dir, sanitize(lif_stem))
    safe_mkdir(base_root)

    sel_sorted = sorted(selected_rows)
    pad = max(3, len(str(len(sel_sorted))))
    si_to_folder: Dict[int,str] = {}
    mapping_rows: List[dict] = []

    for seq, si in enumerate(sel_sorted, start=1):
        info = probe.series[si]
        folder = f"{seq:0{pad}d}__{sanitize(info.name)}"
        si_to_folder[si] = folder
        mapping_rows.append({
            "seq": seq,
            "series_index": si,
            "scene_name": info.name,
            "T": info.T, "C": info.C, "Z": info.Z, "Y": info.Y, "X": info.X,
            "channels": ", ".join(map(str, info.channel_names))
        })
        safe_mkdir(os.path.join(base_root, folder))

    map_csv = os.path.join(base_root, "_index_map.csv")
    try:
        import csv
        with open(map_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
            w.writeheader(); w.writerows(mapping_rows)
    except Exception:
        pass
    try:
        with open(os.path.join(base_root, "_index_map.json"), "w") as f:
            json.dump(mapping_rows, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    return base_root, si_to_folder, map_csv, mapping_rows

# ---------- export (aics) ----------
def export_with_aics(lif_path: str, base_root: str, si_to_folder: Dict[int,str],
                     sel_series: List[int], mode: str,
                     dtype: str, auto: bool, prc_on: bool, prc_low: float, prc_high: float,
                     gamma: float, ch_filter_text: Optional[str], progress_cb=None, log_cb=None):
    from aicsimageio import AICSImage
    try:
        from aicsimageio.readers import ReadlifReader
        img = AICSImage(lif_path, reader=ReadlifReader)
    except Exception:
        img = AICSImage(lif_path)

    scenes = list(img.scenes)
    for si, s in enumerate(scenes):
        if si not in sel_series: continue
        img.set_scene(s)
        data = img.get_image_data("TCZYX")
        T,C,Z,Y,X = data.shape
        try:
            ch_names = list(img.get_channel_names())
            if not ch_names or len(ch_names)!=C: ch_names=[f"C{i}" for i in range(C)]
        except Exception:
            ch_names=[f"C{i}" for i in range(C)]
        keep = parse_channel_filter(ch_filter_text, ch_names) or list(range(C))

        base = os.path.join(base_root, si_to_folder[si])
        safe_mkdir(base)
        if log_cb: log_cb(f"[SCENE {si}] {s}  ->  {os.path.basename(base)}  shape={data.shape}  keep={keep}")

        for t in range(T):
            for c in keep:
                cname = sanitize(str(ch_names[c]))
                if mode == "slices":
                    for z in range(Z):
                        arr = data[t,c,z]
                        arr = norm_for_dtype(arr, dtype, auto, prc_on, prc_low, prc_high, gamma)
                        fn=f"T{t:03d}_C{c:02d}-{cname}_Z{z:03d}.tif"
                        tiff.imwrite(os.path.join(base,fn), arr, imagej=False)
                        if progress_cb: progress_cb(1)
                elif mode == "stacks":
                    arr = data[t,c]
                    arr = norm_for_dtype(arr, dtype, auto, prc_on, prc_low, prc_high, gamma)
                    fn=f"T{t:03d}_C{c:02d}-{cname}_STACK.tif"
                    tiff.imwrite(os.path.join(base,fn), arr, metadata={"axes":"ZYX"}, imagej=False)
                    if progress_cb: progress_cb(1)
                elif mode == "mip":
                    arr = data[t,c].max(axis=0)
                    arr = norm_for_dtype(arr, dtype, auto, prc_on, prc_low, prc_high, gamma)
                    fn=f"T{t:03d}_C{c:02d}-{cname}_MIP.tif"
                    tiff.imwrite(os.path.join(base,fn), arr, imagej=False)
                    if progress_cb: progress_cb(1)

# ---------- export (readlif) ----------
def export_with_readlif(lif_path: str, base_root: str, si_to_folder: Dict[int,str],
                        sel_series: List[int], mode: str,
                        dtype: str, auto: bool, prc_on: bool, prc_low: float, prc_high: float,
                        gamma: float, ch_filter_text: Optional[str], progress_cb=None, log_cb=None):
    import readlif
    r = readlif.Reader(lif_path)
    ser_list = list(r.getSeries())
    for si, s in enumerate(ser_list):
        if si not in sel_series: continue
        sizes = getattr(s,"sizes",{}) or {}
        T = int(sizes.get("t",1)); C = int(sizes.get("c",1)); Z = int(sizes.get("z",1))
        Y = int(sizes.get("y",0)); X = int(sizes.get("x",0))
        ch_names=[]
        for ci in range(C):
            nm=None
            for meth in ("getChannelName","get_channel_name","channelName"):
                if hasattr(s, meth):
                    try: nm = getattr(s,meth)(ci); break
                    except Exception: pass
            ch_names.append(nm if nm else f"C{ci}")
        keep = parse_channel_filter(ch_filter_text, ch_names) or list(range(C))

        sname = getattr(s,"name", f"Series{si}")
        base = os.path.join(base_root, si_to_folder[si])
        safe_mkdir(base)
        if log_cb: log_cb(f"[SERIES {si}] {sname}  ->  {os.path.basename(base)}  sizes=({T},{C},{Z},{Y},{X})  keep={keep}")

        for t in range(T):
            for c in keep:
                cname = sanitize(str(ch_names[c]))
                if mode == "slices":
                    for z in range(Z):
                        arr = s.getFrame(z=z, t=t, channel=c)
                        arr = norm_for_dtype(arr, dtype, auto, prc_on, prc_low, prc_high, gamma)
                        fn=f"T{t:03d}_C{c:02d}-{cname}_Z{z:03d}.tif"
                        tiff.imwrite(os.path.join(base, fn), arr, imagej=False)
                        if progress_cb: progress_cb(1)
                elif mode == "stacks":
                    stack = np.empty((Z, Y, X), dtype=np.float32)
                    for z in range(Z):
                        stack[z] = s.getFrame(z=z, t=t, channel=c).astype(np.float32)
                    arr = norm_for_dtype(stack, dtype, auto, prc_on, prc_low, prc_high, gamma)
                    fn=f"T{t:03d}_C{c:02d}-{cname}_STACK.tif"
                    tiff.imwrite(os.path.join(base, fn), arr, metadata={"axes":"ZYX"}, imagej=False)
                    if progress_cb: progress_cb(1)
                elif mode == "mip":
                    mip = None
                    for z in range(Z):
                        fr = s.getFrame(z=z, t=t, channel=c).astype(np.float32)
                        mip = fr if mip is None else np.maximum(mip, fr)
                    arr = norm_for_dtype(mip, dtype, auto, prc_on, prc_low, prc_high, gamma)
                    fn=f"T{t:03d}_C{c:02d}-{cname}_MIP.tif"
                    tiff.imwrite(os.path.join(base, fn), arr, imagej=False)
                    if progress_cb: progress_cb(1)

# ---------- export thread ----------
class ExportWorker(QThread):
    msg = Signal(str)
    progress = Signal(int, int)  # cur, total
    done = Signal(bool)

    def __init__(self, lif_path: str, out_dir: str, probe: ProbeResult,
                 selected_rows: List[int], mode: str, dtype: str,
                 auto: bool, prc_on: bool, prc_low: float, prc_high: float, gamma: float,
                 ch_filter_text: Optional[str]):
        super().__init__()
        self.lif_path = lif_path
        self.out_dir = out_dir
        self.probe = probe
        self.selected_rows = selected_rows
        self.mode = mode; self.dtype = dtype
        self.auto = auto; self.prc_on = prc_on; self.prc_low = prc_low; self.prc_high = prc_high; self.gamma = gamma
        self.ch_filter_text = ch_filter_text

    def run(self):
        try:
            base_root, si_to_folder, map_csv, mapping_rows = _lif_root_and_map(
                self.out_dir, self.lif_path, self.selected_rows, self.probe
            )
            self.msg.emit(f"[MAP] Sıralı klasörleme: {os.path.basename(base_root)}  →  {len(mapping_rows)} madde")
            self.msg.emit(f"[MAP CSV] {map_csv}")

            total = 0
            for si in self.selected_rows:
                s = self.probe.series[si]
                keep = parse_channel_filter(self.ch_filter_text, s.channel_names) or list(range(s.C))
                per = s.T * len(keep) * (s.Z if self.mode == "slices" else 1)
                total += max(per,1)
            done=0
            self.progress.emit(done, max(total,1))
            def step(n=1):
                nonlocal done
                done += n
                self.progress.emit(done, max(total,1))
            def log(s): self.msg.emit(s)

            if self.probe.backend == "aics":
                export_with_aics(self.lif_path, base_root, si_to_folder, self.selected_rows,
                                 self.mode, self.dtype, self.auto, self.prc_on,
                                 self.prc_low, self.prc_high, self.gamma,
                                 self.ch_filter_text, progress_cb=step, log_cb=log)
            else:
                export_with_readlif(self.lif_path, base_root, si_to_folder, self.selected_rows,
                                    self.mode, self.dtype, self.auto, self.prc_on,
                                    self.prc_low, self.prc_high, self.gamma,
                                    self.ch_filter_text, progress_cb=step, log_cb=log)
            self.msg.emit("[OK] Dönüştürme tamamlandı.")
            self.done.emit(True)
        except Exception as e:
            self.msg.emit("[ERROR] " + str(e))
            self.msg.emit(traceback.format_exc())
            self.done.emit(False)

# ---------- GUI ----------
class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LIF → TIFF Dönüştürücü")
        self.setMinimumSize(QSize(1200, 780))

        # Kademeli Auto dizisi
        self._auto_steps = [
            (1.0, 99.8), (1.0, 99.5), (1.0, 99.0), (1.0, 98.0),
            (1.0, 97.0), (1.0, 96.0), (1.0, 95.0), (1.0, 93.0),
            (1.0, 90.0), (1.0, 87.5), (1.0, 85.0), (1.0, 80.0),
            (1.0, 75.0), (1.0, 70.0)
        ]
        self._auto_i = 0

        self._probe: Optional[ProbeResult] = None
        self._lif_path: Optional[str] = None
        self._probe_worker: Optional[ProbeWorker] = None
        self._export_worker: Optional[ExportWorker] = None
        self._preview_cache: Dict[int, np.ndarray] = {}  # si -> 2D raw float (MIP veya tek dilim)

        self._build_ui()
        self._apply_dark()

    def _apply_dark(self):
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(35,35,37))
        pal.setColor(QPalette.Base, QColor(25,25,26))
        pal.setColor(QPalette.AlternateBase, QColor(40,40,42))
        pal.setColor(QPalette.Button, QColor(50,50,52))
        pal.setColor(QPalette.Text, QColor(230,230,230))
        pal.setColor(QPalette.WindowText, QColor(230,230,230))
        pal.setColor(QPalette.ButtonText, QColor(230,230,230))
        pal.setColor(QPalette.Highlight, QColor(42,130,218))
        pal.setColor(QPalette.HighlightedText, QColor(255,255,255))
        self.setPalette(pal)

    def _build_ui(self):
        w = QWidget(); self.setCentralWidget(w)
        root = QVBoxLayout(w)

        top = QGridLayout()
        self.btn_open = QPushButton("LIF Seç…")
        self.ed_path = QLineEdit(); self.ed_path.setReadOnly(True)
        self.lbl_info = QLabel("—")
        top.addWidget(self.btn_open, 0,0)
        top.addWidget(self.ed_path, 0,1,1,3)
        top.addWidget(self.lbl_info, 1,0,1,4)
        root.addLayout(top)

        mid = QHBoxLayout(); root.addLayout(mid, 1)

        # tablo
        left = QVBoxLayout(); mid.addLayout(left, 3)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["✓","Index","Name","T","C","Z","Size (Y×X)","Channels"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        try:
            self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        except AttributeError:
            self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
            self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        left.addWidget(self.table, 1)

        rowbtns = QHBoxLayout()
        self.btn_sel_all = QPushButton("Tümünü Seç")
        self.btn_sel_none = QPushButton("Temizle")
        self.le_search = QLineEdit(); self.le_search.setPlaceholderText("Tabloda ara…")
        rowbtns.addWidget(self.btn_sel_all); rowbtns.addWidget(self.btn_sel_none); rowbtns.addStretch(1); rowbtns.addWidget(self.le_search)
        left.addLayout(rowbtns)

        # seçenekler + önizleme
        right = QVBoxLayout(); mid.addLayout(right, 2)

        io_g = QGroupBox("Çıkış & Mod"); io = QGridLayout(io_g)
        self.ed_out = QLineEdit(os.path.abspath("./export"))
        self.btn_out = QPushButton("Klasör Seç")
        self.mode = QComboBox(); self.mode.addItems(["slices (Z ayrı dosyalar)","stacks (Z-yığını)","mip (max proj)"])
        self.dtype = QComboBox(); self.dtype.addItems(["uint16","uint8","orig"])
        io.addWidget(QLabel("Çıkış klasörü:"),0,0); io.addWidget(self.ed_out,0,1); io.addWidget(self.btn_out,0,2)
        io.addWidget(QLabel("Export modu:"),1,0); io.addWidget(self.mode,1,1,1,2)
        io.addWidget(QLabel("Bit derinliği:"),2,0); io.addWidget(self.dtype,2,1,1,2)
        right.addWidget(io_g)

        ch_g = QGroupBox("Kanal Seçimi"); ch = QGridLayout(ch_g)
        self.ed_channels = QLineEdit(); self.ed_channels.setPlaceholderText("Hepsi (boş bırak)  |  örn: 0,2  veya  DAPI,GFP")
        ch.addWidget(QLabel("Filtre:"),0,0); ch.addWidget(self.ed_channels,0,1,1,2)
        right.addWidget(ch_g)

        ab_g = QGroupBox("Auto-brightness"); ab = QGridLayout(ab_g)
        self.cb_auto = QCheckBox("Aç")
        self.cb_use_prc = QCheckBox("Percentile kullan")
        self.sp_low = QDoubleSpinBox(); self.sp_low.setRange(0,50); self.sp_low.setValue(1.0); self.sp_low.setSuffix(" %")
        self.sp_high = QDoubleSpinBox(); self.sp_high.setRange(50,100); self.sp_high.setValue(99.8); self.sp_high.setSuffix(" %")
        self.sp_gamma = QDoubleSpinBox(); self.sp_gamma.setRange(0.10, 5.0); self.sp_gamma.setSingleStep(0.05); self.sp_gamma.setValue(1.0)
        ab.addWidget(self.cb_auto,0,0); ab.addWidget(self.cb_use_prc,0,1,1,2)
        ab.addWidget(QLabel("Low:"),1,0); ab.addWidget(self.sp_low,1,1)
        ab.addWidget(QLabel("High:"),1,2); ab.addWidget(self.sp_high,1,3)
        ab.addWidget(QLabel("Gamma:"),2,0); ab.addWidget(self.sp_gamma,2,1)

        self.btn_auto_step = QPushButton("Auto (kademeli)")
        self.btn_auto_reset = QPushButton("Auto sıfırla")
        ab.addWidget(self.btn_auto_step, 3, 0, 1, 2)
        ab.addWidget(self.btn_auto_reset, 3, 2, 1, 2)
        right.addWidget(ab_g)

        # --- Önizleme paneli ---
        pv_g = QGroupBox("Önizleme (yalnızca gösterim)"); pv = QVBoxLayout(pv_g)
        self.lbl_pv_info = QLabel("Seçili sahnenin T=0, ilk kanal, Z→MIP")
        self.preview_label = QLabel("—")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(320, 240)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        pv.addWidget(self.lbl_pv_info)
        pv.addWidget(self.preview_label, 1)
        right.addWidget(pv_g, 1)

        runrow = QHBoxLayout()
        self.btn_run = QPushButton("▶ Seçili Sahneleri Dönüştür")
        self.btn_cancel = QPushButton("■ İptal"); self.btn_cancel.setEnabled(False)
        runrow.addWidget(self.btn_run); runrow.addWidget(self.btn_cancel); right.addLayout(runrow)

        self.prog = QProgressBar(); root.addWidget(self.prog)
        self.log = QTextEdit(); self.log.setReadOnly(True); root.addWidget(self.log, 1)

        # sinyaller
        self.btn_open.clicked.connect(self._open_lif)
        self.btn_out.clicked.connect(self._choose_out)
        self.btn_sel_all.clicked.connect(self._sel_all)
        self.btn_sel_none.clicked.connect(self._sel_none)
        self.btn_run.clicked.connect(self._run)
        self.btn_cancel.clicked.connect(self._cancel)
        self.le_search.textChanged.connect(self._filter_table)
        self.table.itemSelectionChanged.connect(self._update_preview)  # satır seçimi değiştiğinde önizleme

        # kademeli auto sinyalleri + kısayollar
        self.btn_auto_step.clicked.connect(self._auto_step_clicked)
        self.btn_auto_reset.clicked.connect(self._auto_reset_clicked)
        QShortcut(QKeySequence("A"), self, activated=self._auto_step_clicked)
        QShortcut(QKeySequence("R"), self, activated=self._auto_reset_clicked)

    # ---------- UI helpers ----------
    def _choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "Çıkış klasörü", self.ed_out.text() or ".")
        if d: self.ed_out.setText(d)

    def _sel_all(self):
        for r in range(self.table.rowCount()):
            it = self.table.item(r,0)
            if it: it.setCheckState(Qt.Checked)

    def _sel_none(self):
        for r in range(self.table.rowCount()):
            it = self.table.item(r,0)
            if it: it.setCheckState(Qt.Unchecked)

    def _filter_table(self, text: str):
        text = text.strip().lower()
        for r in range(self.table.rowCount()):
            any_match = any((self.table.item(r,c) and text in self.table.item(r,c).text().lower())
                            for c in range(1, self.table.columnCount()))
            self.table.setRowHidden(r, (len(text)>0 and not any_match))

    def _fill_table(self, probe: ProbeResult):
        self.table.setRowCount(0)
        for s in probe.series:
            r = self.table.rowCount()
            self.table.insertRow(r)
            chk = QTableWidgetItem(); chk.setCheckState(Qt.Checked)
            self.table.setItem(r, 0, chk)
            self.table.setItem(r, 1, QTableWidgetItem(str(s.index)))
            self.table.setItem(r, 2, QTableWidgetItem(s.name))
            self.table.setItem(r, 3, QTableWidgetItem(str(s.T)))
            self.table.setItem(r, 4, QTableWidgetItem(str(s.C)))
            self.table.setItem(r, 5, QTableWidgetItem(str(s.Z)))
            self.table.setItem(r, 6, QTableWidgetItem(f"{s.Y}×{s.X}"))
            self.table.setItem(r, 7, QTableWidgetItem(", ".join(map(str, s.channel_names))))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
        self._preview_cache.clear()
        self._update_preview()

    def _gather_selected_rows(self) -> List[int]:
        rows=[]
        for r in range(self.table.rowCount()):
            it = self.table.item(r,0)
            if it and it.checkState() == Qt.Checked:
                try:
                    rows.append(int(self.table.item(r,1).text()))
                except Exception:
                    pass
        return rows

    def _selected_series_index(self) -> Optional[int]:
        rows = self.table.selectionModel().selectedRows()
        if not rows: 
            return None
        try:
            return int(self.table.item(rows[0].row(), 1).text())
        except Exception:
            return None

    # ---------- actions ----------
    def _open_lif(self):
        fn, _ = QFileDialog.getOpenFileName(self, "LIF dosyası seç", "", "Leica LIF (*.lif)")
        if not fn: return
        self._lif_path = fn
        self.ed_path.setText(fn)
        self.log.append(f"[INFO] {fn} açılıyor… (metadata)")
        self.lbl_info.setText("Taranıyor…")
        self.table.setRowCount(0)
        self._probe_worker = ProbeWorker(fn)
        self._probe_worker.ok.connect(self._on_probe_ok)
        self._probe_worker.err.connect(self._on_probe_err)
        self._probe_worker.start()

    @Slot(object)
    def _on_probe_ok(self, probe: ProbeResult):
        self._probe = probe
        self._fill_table(probe)
        self.lbl_info.setText(f"{len(probe.series)} sahne bulundu — Okuyucu: {probe.backend}")
        self.log.append("[OK] Sahne listesi hazır.")

    @Slot(str)
    def _on_probe_err(self, msg: str):
        self._probe = None
        self.lbl_info.setText("—")
        self.preview_label.setText("—")
        self._preview_cache.clear()
        self.log.append("[ERROR] " + msg)

    def _run(self):
        if not self._lif_path or not self._probe:
            self.log.append("[WARN] Önce bir .lif açın.")
            return
        sel = self._gather_selected_rows()
        if not sel:
            self.log.append("[WARN] En az bir sahne seçin.")
            return
        out_dir = self.ed_out.text().strip() or "./export"
        safe_mkdir(out_dir)

        mode_map = {"slices (Z ayrı dosyalar)":"slices", "stacks (Z-yığını)":"stacks", "mip (max proj)":"mip"}
        mode = mode_map[self.mode.currentText()]
        dtype = self.dtype.currentText()

        self.prog.setValue(0)
        self.btn_run.setEnabled(False); self.btn_cancel.setEnabled(True)

        self._export_worker = ExportWorker(
            lif_path=self._lif_path, out_dir=out_dir, probe=self._probe,
            selected_rows=sel, mode=mode, dtype=dtype,
            auto=self.cb_auto.isChecked(), prc_on=self.cb_use_prc.isChecked(),
            prc_low=self.sp_low.value(), prc_high=self.sp_high.value(),
            gamma=self.sp_gamma.value(), ch_filter_text=self.ed_channels.text().strip() or None
        )
        self._export_worker.msg.connect(self.log.append)
        self._export_worker.progress.connect(self._on_progress)
        self._export_worker.done.connect(self._on_done)
        self._export_worker.start()
        self.log.append(f"[RUN] {len(sel)} sahne, mod={mode}, dtype={dtype}, out={out_dir}")

    def _cancel(self):
        self.log.append("[INFO] İptal (iş parçacığı tamamlandığında durur).")

    @Slot(int,int)
    def _on_progress(self, cur:int, tot:int):
        self.prog.setMaximum(max(1, tot))
        self.prog.setValue(cur)

    @Slot(bool)
    def _on_done(self, ok: bool):
        self.btn_run.setEnabled(True); self.btn_cancel.setEnabled(False)
        if ok: self.log.append("[DONE] Bitti.")
        else:  self.log.append("[FAIL] Hata ile sonlandı.")

    # ---------- Önizleme ----------
    def _load_preview_array(self, si: int) -> Optional[np.ndarray]:
        """Seçili sahnenin T=0, ilk kanalının 2D raw (MIP ya da tek dilim) görüntüsünü döndürür."""
        if not self._probe or self._lif_path is None: 
            return None
        if si in self._preview_cache:
            return self._preview_cache[si]

        s_info = self._probe.series[si]
        # Kanal seçimi
        keep = parse_channel_filter(self.ed_channels.text().strip() or None, s_info.channel_names) \
               or list(range(s_info.C))
        c = keep[0] if keep else 0

        try:
            if self._probe.backend == "aics":
                from aicsimageio import AICSImage
                try:
                    from aicsimageio.readers import ReadlifReader
                    img = AICSImage(self._lif_path, reader=ReadlifReader)
                except Exception:
                    img = AICSImage(self._lif_path)
                img.set_scene(si)
                # sadece gerekli dilimleri alalım
                data = img.get_image_data("TCZYX")  # (T,C,Z,Y,X)
                arr = data[0, c]  # (Z,Y,X) veya (Y,X) ise broadcast eder
                arr = arr if arr.ndim == 2 else arr.max(axis=0)
                raw = arr.astype(np.float32, copy=False)
            else:
                import readlif
                r = readlif.Reader(self._lif_path)
                s = list(r.getSeries())[si]
                Z = int(getattr(s, "sizes", {}).get("z", 1))
                if Z > 1:
                    mip = None
                    for z in range(Z):
                        fr = s.getFrame(z=z, t=0, channel=c).astype(np.float32)
                        mip = fr if mip is None else np.maximum(mip, fr)
                    raw = mip
                else:
                    raw = s.getFrame(z=0, t=0, channel=c).astype(np.float32)
        except Exception as e:
            self.log.append(f"[PREVIEW] Hata: {e}")
            return None

        self._preview_cache[si] = raw
        return raw

    def _update_preview(self):
        si = self._selected_series_index()
        if si is None:
            self.preview_label.setText("—")
            return
        raw = self._load_preview_array(si)
        if raw is None:
            self.preview_label.setText("—")
            return

        img8 = self._make_display_image(raw)
        qimg = QImage(img8.data, img8.shape[1], img8.shape[0], img8.strides[0], QImage.Format_Grayscale8)
        pix = QPixmap.fromImage(qimg).scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(pix)

    def _make_display_image(self, raw2d: np.ndarray) -> np.ndarray:
        """Auto/percentile/gamma ayarlarına göre 0..255 uint8 görüntü (yalnızca görüntüleme)."""
        a = raw2d
        if self.cb_auto.isChecked() and self.cb_use_prc.isChecked():
            a = percentile_norm(a, self.sp_low.value(), self.sp_high.value(), self.sp_gamma.value())
        elif self.cb_auto.isChecked():
            # min-max + gamma
            a = a.astype(np.float32, copy=False)
            mn, mx = float(a.min()), float(a.max())
            if mx > mn:
                a = (a - mn) / (mx - mn)
            else:
                a = np.zeros_like(a, dtype=np.float32)
            g = self.sp_gamma.value()
            if g and g != 1.0: a = a ** g
        else:
            # hiç dokunma → görünür olsun diye min-max
            a = a.astype(np.float32, copy=False)
            mn, mx = float(a.min()), float(a.max())
            a = np.zeros_like(a) if mx <= mn else (a - mn) / (mx - mn)

        img8 = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
        return img8

    # ---------- Kademeli Auto ----------
    def _auto_apply_pair(self, low: float, high: float):
        self.cb_auto.setChecked(True)
        self.cb_use_prc.setChecked(True)
        high = max(min(high, 100.0), 50.0)
        low  = max(min(low,  50.0),  0.0)
        self.sp_low.setValue(low)
        self.sp_high.setValue(high)
        self.log.append(f"[AUTO] Percentile low={low:.2f}%, high={high:.2f}%")
        self._update_preview()  # her basışta önizlemeyi yenile

    def _auto_step_clicked(self):
        low, high = self._auto_steps[self._auto_i]
        self._auto_apply_pair(low, high)
        self._auto_i = (self._auto_i + 1) % len(self._auto_steps)

    def _auto_reset_clicked(self):
        self._auto_i = 0
        low, high = self._auto_steps[0]
        self._auto_apply_pair(low, high)

# ---------- main ----------
def main():
    app = QApplication(sys.argv)
    win = Main()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
