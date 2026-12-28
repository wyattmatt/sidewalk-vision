import argparse
import json
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from kalman_tracking import (
    DEFAULT_REFERENCE_FPS,
    register_time_aware_tracker,
    set_tracking_frame_timestamp,
)


TARGET_CLASS_ALIASES = {
    "person": {"person"},
    "car": {"car"},
    "motorcycle": {"motorcycle", "motorbike"},
    "cart": {
        "cart",
        "hand cart",
        "handcart",
        "push cart",
        "pushcart",
        "trolley",
        "gerobak",
    },
}
PARKING_CLASS_NAMES = {"car", "motorcycle", "cart"}
PARKING_DURATION_SECONDS = 60


class WebcamDetectionApp:
    def __init__(self, root: tk.Tk, camera_index: int, model_path: str) -> None:
        self.root = root
        self.root.title("YOLOv8 - Deteksi Objek Webcam")
        self.root.geometry("1120x720")
        self.root.minsize(850, 560)
        self.root.configure(bg="#111827")

        self.camera_var = tk.StringVar(value=str(camera_index))
        self.model_var = tk.StringVar(value=model_path)
        self.confidence_var = tk.DoubleVar(value=0.25)
        self.iou_var = tk.DoubleVar(value=0.45)
        self.image_size_var = tk.StringVar(value="640")
        self.boxes_var = tk.BooleanVar(value=True)
        self.labels_var = tk.BooleanVar(value=True)
        self.show_confidence_var = tk.BooleanVar(value=True)
        self.target_vars = {
            "person": tk.BooleanVar(value=True),
            "car": tk.BooleanVar(value=True),
            "motorcycle": tk.BooleanVar(value=True),
            "cart": tk.BooleanVar(value=True),
        }
        self.status_var = tk.StringVar(value="Siap. Atur opsi lalu tekan Mulai.")
        self.stats_var = tk.StringVar(value="FPS: --   |   Objek: --")

        self.zone_path = Path(__file__).with_name("sidewalk_zone.json")
        self.zone_points = self._load_zone()
        self.pending_zone_points: list[tuple[float, float]] = []
        self.drawing_zone = False
        self.display_image_box: tuple[int, int, int, int] | None = None

        self.settings_lock = threading.Lock()
        self.settings = self._current_settings()
        self.frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self.message_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(30, self._process_queues)

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#111827")
        header.pack(fill="x", padx=20, pady=(16, 10))
        tk.Label(
            header,
            text="YOLOv8  /  WEBCAM",
            bg="#111827",
            fg="#f9fafb",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Deteksi objek langsung dengan pengaturan yang bisa diubah saat berjalan",
            bg="#111827",
            fg="#9ca3af",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))

        content = tk.Frame(self.root, bg="#111827")
        content.pack(fill="both", expand=True, padx=20, pady=(0, 14))

        panel = tk.Frame(content, bg="#1f2937", width=320)
        panel.pack(side="left", fill="y", padx=(0, 14))
        panel.pack_propagate(False)
        panel_canvas = tk.Canvas(panel, bg="#1f2937", highlightthickness=0, width=300)
        panel_scrollbar = ttk.Scrollbar(panel, orient="vertical", command=panel_canvas.yview)
        panel_canvas.configure(yscrollcommand=panel_scrollbar.set)
        panel_canvas.pack(side="left", fill="both", expand=True)
        panel_scrollbar.pack(side="right", fill="y")
        settings_panel = tk.Frame(panel_canvas, bg="#1f2937")
        settings_window = panel_canvas.create_window(
            (0, 0), window=settings_panel, anchor="nw"
        )
        settings_panel.bind(
            "<Configure>",
            lambda _: panel_canvas.configure(
                scrollregion=panel_canvas.bbox("all")
            ),
        )
        panel_canvas.bind(
            "<Configure>",
            lambda event: panel_canvas.itemconfigure(settings_window, width=event.width),
        )
        self._build_settings_panel(settings_panel)

        preview = tk.Frame(content, bg="#1f2937")
        preview.pack(side="left", fill="both", expand=True)
        self.video_label = tk.Label(
            preview,
            text="Kamera belum dimulai",
            bg="#030712",
            fg="#9ca3af",
            font=("Segoe UI", 14),
        )
        self.video_label.pack(fill="both", expand=True, padx=10, pady=(10, 6))
        self.video_label.bind("<Button-1>", self._add_zone_point)
        tk.Label(
            preview,
            textvariable=self.stats_var,
            bg="#1f2937",
            fg="#d1d5db",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=12, pady=(2, 8))

        footer = tk.Frame(self.root, bg="#111827")
        footer.pack(fill="x", padx=20, pady=(0, 12))
        tk.Label(
            footer,
            textvariable=self.status_var,
            bg="#111827",
            fg="#d1d5db",
            anchor="w",
            font=("Segoe UI", 9),
        ).pack(fill="x")

    def _build_settings_panel(self, panel: tk.Frame) -> None:
        tk.Label(
            panel,
            text="PENGATURAN",
            bg="#1f2937",
            fg="#f9fafb",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=16, pady=(16, 12))

        self._section_label(panel, "Indeks webcam")
        tk.Spinbox(
            panel,
            from_=0,
            to=10,
            textvariable=self.camera_var,
            command=self._update_settings,
            bg="#111827",
            fg="#f9fafb",
            insertbackground="#f9fafb",
            buttonbackground="#374151",
            relief="flat",
        ).pack(fill="x", padx=16, pady=(4, 12), ipady=5)

        self._section_label(panel, "File model (.pt)")
        model_row = tk.Frame(panel, bg="#1f2937")
        model_row.pack(fill="x", padx=16, pady=(4, 12))
        tk.Entry(
            model_row,
            textvariable=self.model_var,
            bg="#111827",
            fg="#f9fafb",
            insertbackground="#f9fafb",
            relief="flat",
        ).pack(side="left", fill="x", expand=True, ipady=7)
        tk.Button(
            model_row,
            text="...",
            command=self._browse_model,
            bg="#374151",
            fg="#f9fafb",
            activebackground="#4b5563",
            activeforeground="#ffffff",
            relief="flat",
            width=3,
        ).pack(side="left", padx=(6, 0), ipady=4)

        self._section_label(panel, "Confidence")
        self._add_scale(panel, self.confidence_var, 0.05, 0.95)
        self._section_label(panel, "IoU (NMS)")
        self._add_scale(panel, self.iou_var, 0.10, 0.90)

        self._section_label(panel, "Ukuran inferensi")
        size_picker = ttk.Combobox(
            panel,
            textvariable=self.image_size_var,
            values=("320", "480", "640", "960"),
            state="readonly",
        )
        size_picker.pack(fill="x", padx=16, pady=(4, 12), ipady=3)
        size_picker.bind("<<ComboboxSelected>>", self._update_settings)

        self._section_label(panel, "Target objek")
        for key, label in (
            ("person", "Orang"),
            ("car", "Mobil"),
            ("motorcycle", "Motor"),
            ("cart", "Gerobak (model khusus)"),
        ):
            tk.Checkbutton(
                panel,
                text=label,
                variable=self.target_vars[key],
                command=self._update_settings,
                bg="#1f2937",
                fg="#e5e7eb",
                activebackground="#1f2937",
                activeforeground="#ffffff",
                selectcolor="#111827",
                font=("Segoe UI", 9),
            ).pack(anchor="w", padx=14, pady=1)

        self._section_label(panel, "Zona trotoar")
        tk.Label(
            panel,
            text="Klik Gambar zona, lalu klik titik-titik batas di preview (min. 3).",
            bg="#1f2937",
            fg="#9ca3af",
            justify="left",
            wraplength=275,
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=16, pady=(3, 6))
        zone_buttons = tk.Frame(panel, bg="#1f2937")
        zone_buttons.pack(fill="x", padx=16, pady=(0, 5))
        tk.Button(
            zone_buttons,
            text="Gambar zona",
            command=self._begin_zone_drawing,
            bg="#374151",
            fg="#ffffff",
            activebackground="#4b5563",
            activeforeground="#ffffff",
            relief="flat",
        ).pack(side="left", fill="x", expand=True, ipady=5)
        tk.Button(
            zone_buttons,
            text="Simpan poligon",
            command=self._save_zone,
            bg="#374151",
            fg="#ffffff",
            activebackground="#4b5563",
            activeforeground="#ffffff",
            relief="flat",
        ).pack(side="left", fill="x", expand=True, padx=(6, 0), ipady=5)
        tk.Button(
            panel,
            text="Hapus zona tersimpan",
            command=self._clear_zone,
            bg="#374151",
            fg="#ffffff",
            activebackground="#4b5563",
            activeforeground="#ffffff",
            relief="flat",
        ).pack(fill="x", padx=16, pady=(0, 9), ipady=4)
        tk.Label(
            panel,
            text="Indikasi parkir: kendaraan/gerobak terdeteksi di zona > 60 detik.",
            bg="#1f2937",
            fg="#fbbf24",
            justify="left",
            wraplength=275,
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=16, pady=(0, 10))

        self._section_label(panel, "Tampilan hasil")
        for label, variable in (
            ("Kotak deteksi", self.boxes_var),
            ("Nama kelas", self.labels_var),
            ("Nilai confidence", self.show_confidence_var),
        ):
            tk.Checkbutton(
                panel,
                text=label,
                variable=variable,
                command=self._update_settings,
                bg="#1f2937",
                fg="#e5e7eb",
                activebackground="#1f2937",
                activeforeground="#ffffff",
                selectcolor="#111827",
                font=("Segoe UI", 9),
            ).pack(anchor="w", padx=14, pady=1)

        buttons = tk.Frame(panel, bg="#1f2937")
        buttons.pack(fill="x", padx=16, pady=(18, 12))
        self.start_button = tk.Button(
            buttons,
            text="Mulai",
            command=self._start,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
        )
        self.start_button.pack(side="left", fill="x", expand=True, ipady=7)
        self.stop_button = tk.Button(
            buttons,
            text="Hentikan",
            command=self._stop,
            state="disabled",
            bg="#374151",
            fg="#ffffff",
            activebackground="#4b5563",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10),
        )
        self.stop_button.pack(side="left", fill="x", expand=True, padx=(8, 0), ipady=7)

    def _section_label(self, parent: tk.Frame, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg="#1f2937",
            fg="#d1d5db",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16)

    def _add_scale(
        self, parent: tk.Frame, variable: tk.DoubleVar, minimum: float, maximum: float
    ) -> None:
        tk.Scale(
            parent,
            variable=variable,
            from_=minimum,
            to=maximum,
            resolution=0.05,
            orient="horizontal",
            command=self._update_settings,
            bg="#1f2937",
            fg="#e5e7eb",
            troughcolor="#374151",
            activebackground="#3b82f6",
            highlightthickness=0,
            showvalue=True,
            font=("Segoe UI", 8),
        ).pack(fill="x", padx=12, pady=(0, 8))

    def _current_settings(self) -> dict:
        return {
            "confidence": self.confidence_var.get(),
            "iou": self.iou_var.get(),
            "imgsz": int(self.image_size_var.get()),
            "boxes": self.boxes_var.get(),
            "labels": self.labels_var.get(),
            "show_confidence": self.show_confidence_var.get(),
            "targets": {name for name, variable in self.target_vars.items() if variable.get()},
        }

    def _update_settings(self, _: object = None) -> None:
        with self.settings_lock:
            self.settings = self._current_settings()

    def _load_zone(self) -> list[tuple[float, float]]:
        if not self.zone_path.exists():
            return []
        data = json.loads(self.zone_path.read_text(encoding="utf-8"))
        points = data.get("points") if isinstance(data, dict) else None
        if not isinstance(points, list):
            raise ValueError(f"Format zona trotoar tidak valid: {self.zone_path}")

        zone: list[tuple[float, float]] = []
        for point in points:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(isinstance(value, (int, float)) for value in point)
                or not all(math.isfinite(value) and 0 <= value <= 1 for value in point)
            ):
                raise ValueError(f"Koordinat zona trotoar tidak valid: {self.zone_path}")
            zone.append((float(point[0]), float(point[1])))
        if zone and len(zone) < 3:
            raise ValueError(f"Poligon zona harus memiliki setidaknya 3 titik: {self.zone_path}")
        return zone

    def _begin_zone_drawing(self) -> None:
        self.pending_zone_points = []
        self.drawing_zone = True
        self.status_var.set("Klik titik-titik batas trotoar pada preview, lalu simpan poligon.")

    def _add_zone_point(self, event: tk.Event) -> None:
        if not self.drawing_zone or self.display_image_box is None:
            return
        offset_x, offset_y, display_width, display_height = self.display_image_box
        relative_x = (event.x - offset_x) / display_width
        relative_y = (event.y - offset_y) / display_height
        if 0 <= relative_x <= 1 and 0 <= relative_y <= 1:
            self.pending_zone_points.append((relative_x, relative_y))
            self.status_var.set(
                f"Titik zona: {len(self.pending_zone_points)}. "
                "Tambahkan minimal 3 titik, lalu simpan poligon."
            )

    def _save_zone(self) -> None:
        if len(self.pending_zone_points) < 3:
            messagebox.showwarning(
                "Poligon belum lengkap", "Klik setidaknya 3 titik pada gambar webcam."
            )
            return
        points = self.pending_zone_points.copy()
        try:
            self.zone_path.write_text(
                json.dumps({"points": points}, indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            messagebox.showerror("Gagal menyimpan zona", str(error))
            return
        self.zone_points = points
        self.pending_zone_points = []
        self.drawing_zone = False
        self.status_var.set(f"Zona trotoar tersimpan di {self.zone_path.name}.")

    def _clear_zone(self) -> None:
        if not messagebox.askyesno("Hapus zona", "Hapus poligon trotoar yang tersimpan?"):
            return
        try:
            self.zone_path.write_text(
                json.dumps({"points": []}, indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            messagebox.showerror("Gagal menghapus zona", str(error))
            return
        self.zone_points = []
        self.pending_zone_points = []
        self.drawing_zone = False
        self.status_var.set("Zona trotoar dihapus.")

    def _draw_zone_overlay(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        for points, color, closed in (
            (self.zone_points, (80, 220, 120), True),
            (self.pending_zone_points, (0, 220, 255), False),
        ):
            pixels = [
                (int(x * width), int(y * height))
                for x, y in points
            ]
            if len(pixels) >= 2:
                polygon = np.array(pixels, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [polygon], closed, color, 2)
            for point in pixels:
                cv2.circle(frame, point, 4, color, -1)

    def _browse_model(self) -> None:
        selected = filedialog.askopenfilename(
            title="Pilih bobot model YOLO",
            filetypes=(("Model YOLO", "*.pt"), ("Semua file", "*.*")),
        )
        if selected:
            self.model_var.set(selected)

    def _start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            camera_index = int(self.camera_var.get())
            if camera_index < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Indeks webcam tidak valid", "Masukkan angka 0 atau lebih.")
            return

        model_path = self.model_var.get().strip()
        if not model_path:
            messagebox.showerror("Model belum dipilih", "Masukkan nama atau file model .pt.")
            return
        if ("/" in model_path or "\\" in model_path) and not Path(model_path).is_file():
            messagebox.showerror("Model tidak ditemukan", f"File model tidak ditemukan:\n{model_path}")
            return

        self._update_settings()
        if not self.settings["targets"]:
            messagebox.showerror("Target belum dipilih", "Pilih setidaknya satu target objek.")
            return
        self.stop_event.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set("Memuat model dan membuka webcam...")
        self.worker = threading.Thread(
            target=self._detect,
            args=(camera_index, model_path, self.settings.copy()),
            daemon=True,
        )
        self.worker.start()

    def _stop(self) -> None:
        self.stop_event.set()
        self.stop_button.configure(state="disabled")
        self.status_var.set("Menghentikan deteksi...")

    def _detect(self, camera_index: int, model_path: str, initial_settings: dict) -> None:
        camera = None
        try:
            model = YOLO(model_path)
            model_names = model.names
            name_items = (
                model_names.items()
                if isinstance(model_names, dict)
                else enumerate(model_names)
            )
            target_for_class: dict[int, str] = {}
            for class_id, class_name in name_items:
                normalized_name = str(class_name).casefold().replace("_", " ").strip()
                for target, aliases in TARGET_CLASS_ALIASES.items():
                    if normalized_name in aliases:
                        target_for_class[int(class_id)] = target
                        break
            if not any(
                target in initial_settings["targets"]
                for target in target_for_class.values()
            ):
                raise RuntimeError(
                    "Model ini tidak memiliki kelas target yang dipilih. "
                    "Pilih model yang mengenali person, car, motorcycle, atau gerobak."
                )

            camera = cv2.VideoCapture(camera_index)
            if not camera.isOpened():
                raise RuntimeError(
                    f"Tidak bisa membuka webcam indeks {camera_index}. "
                    "Coba indeks lain atau periksa izin kamera."
                )

            reference_fps = camera.get(cv2.CAP_PROP_FPS)
            using_default_reference_fps = (
                not math.isfinite(reference_fps) or reference_fps <= 0
            )
            if using_default_reference_fps:
                reference_fps = DEFAULT_REFERENCE_FPS
            register_time_aware_tracker(reference_fps)

            missing_targets = initial_settings["targets"] - set(target_for_class.values())
            status = (
                "Deteksi berjalan. Filter/confidence berlaku langsung; "
                "kamera dan model berlaku saat Mulai berikutnya."
            )
            if using_default_reference_fps:
                status += (
                    f" FPS webcam tidak tersedia; Kalman memakai referensi "
                    f"{DEFAULT_REFERENCE_FPS:.0f} FPS."
                )
            if len(self.zone_points) < 3:
                status += " Gambar dan simpan poligon trotoar untuk mengaktifkan indikasi parkir."
            if missing_targets:
                missing_labels = {
                    "person": "orang",
                    "car": "mobil",
                    "motorcycle": "motor",
                    "cart": "gerobak",
                }
                status += " Kelas tidak tersedia: " + ", ".join(
                    missing_labels[target] for target in sorted(missing_targets)
                ) + "."
            self.message_queue.put(("status", status))
            tracked_objects: dict[int, dict] = {}

            while not self.stop_event.is_set():
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Tidak bisa membaca gambar dari webcam.")
                frame_timestamp = time.monotonic()

                with self.settings_lock:
                    settings = self.settings.copy()
                started_at = time.perf_counter()
                active_class_ids = [
                    class_id
                    for class_id, target in target_for_class.items()
                    if target in settings["targets"]
                ]
                if not active_class_ids:
                    self._put_latest_frame((frame, 0.0, 0, 0))
                    continue
                set_tracking_frame_timestamp(frame_timestamp)
                result = model.track(
                    frame,
                    conf=settings["confidence"],
                    iou=settings["iou"],
                    imgsz=settings["imgsz"],
                    classes=active_class_ids,
                    persist=True,
                    tracker="tracktrack.yaml",
                    verbose=False,
                )[0]
                annotated = result.plot(
                    boxes=settings["boxes"],
                    labels=settings["labels"],
                    conf=settings["show_confidence"],
                )
                now = time.monotonic()
                height, width = frame.shape[:2]
                zone_points = self.zone_points.copy()
                polygon = np.array(
                    [(int(x * width), int(y * height)) for x, y in zone_points],
                    dtype=np.float32,
                )
                observed_ids: set[int] = set()

                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().cpu().tolist()
                    coordinates = result.boxes.xyxy.cpu().tolist()
                    class_indexes = result.boxes.cls.int().cpu().tolist()
                    for track_id, bounds, class_id in zip(
                        track_ids, coordinates, class_indexes
                    ):
                        observed_ids.add(track_id)
                        target = target_for_class.get(class_id)
                        if target not in PARKING_CLASS_NAMES:
                            continue

                        left, top, right, bottom = bounds
                        anchor = ((left + right) / 2, bottom)
                        in_zone = len(polygon) >= 3 and cv2.pointPolygonTest(
                            polygon, anchor, False
                        ) >= 0
                        if not in_zone:
                            tracked_objects.pop(track_id, None)
                            continue

                        state = tracked_objects.setdefault(
                            track_id,
                            {"entered_at": now, "last_seen": now, "alerted": False},
                        )
                        state["last_seen"] = now
                        elapsed = now - state["entered_at"]
                        target_label = {
                            "car": "Mobil",
                            "motorcycle": "Motor",
                            "cart": "Gerobak",
                        }[target]
                        message = f"{target_label} #{track_id}: {elapsed:.0f} dtk di zona"
                        if elapsed > PARKING_DURATION_SECONDS:
                            message = f"INDIKASI PARKIR: {target_label} #{track_id} > 60 dtk"
                            if not state["alerted"]:
                                self.message_queue.put(("alert", message))
                                state["alerted"] = True
                        cv2.putText(
                            annotated,
                            message,
                            (max(0, int(left)), max(22, int(top) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 255) if state["alerted"] else (0, 220, 255),
                            2,
                            cv2.LINE_AA,
                        )

                for track_id, state in list(tracked_objects.items()):
                    if track_id not in observed_ids and now - state["last_seen"] > 2:
                        del tracked_objects[track_id]

                fps = 1.0 / max(time.perf_counter() - started_at, 1e-6)
                alert_count = sum(state["alerted"] for state in tracked_objects.values())
                self._put_latest_frame((annotated, fps, len(result.boxes), alert_count))
        except Exception as error:
            self.message_queue.put(("error", str(error)))
        finally:
            if camera is not None:
                camera.release()
            self.message_queue.put(("done", ""))

    def _put_latest_frame(self, frame_data: tuple) -> None:
        try:
            self.frame_queue.put_nowait(frame_data)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            self.frame_queue.put_nowait(frame_data)

    def _process_queues(self) -> None:
        while True:
            try:
                kind, message = self.message_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status_var.set(message)
            elif kind == "error":
                self.status_var.set("Deteksi berhenti karena terjadi kesalahan.")
                messagebox.showerror("Deteksi gagal", message)
            elif kind == "alert":
                self.status_var.set(f"PERLU VERIFIKASI: {message}")
            elif kind == "done":
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if self.status_var.get() == "Menghentikan deteksi...":
                    self.status_var.set("Deteksi dihentikan.")

        try:
            frame, fps, object_count, alert_count = self.frame_queue.get_nowait()
        except queue.Empty:
            pass
        else:
            height, width = frame.shape[:2]
            self._draw_zone_overlay(frame)
            view_width = max(self.video_label.winfo_width(), 1)
            view_height = max(self.video_label.winfo_height(), 1)
            scale = min(view_width / width, view_height / height)
            display_width = max(1, int(width * scale))
            display_height = max(1, int(height * scale))
            offset_x = (view_width - display_width) // 2
            offset_y = (view_height - display_height) // 2
            self.display_image_box = (
                offset_x,
                offset_y,
                display_width,
                display_height,
            )
            resized = cv2.resize(
                frame,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
            )
            rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            self.photo = ImageTk.PhotoImage(Image.fromarray(rgb_frame))
            self.video_label.configure(image=self.photo, text="")
            self.stats_var.set(
                f"FPS: {fps:.1f}   |   Objek: {object_count}   |   "
                f"Indikasi >60 dtk: {alert_count}"
            )

        self.root.after(30, self._process_queues)

    def _close(self) -> None:
        self.stop_event.set()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 object detection from a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam awal (default: 0).")
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Nama atau path bobot model (default: yolov8n.pt).",
    )
    args = parser.parse_args()

    root = tk.Tk()
    try:
        WebcamDetectionApp(root, args.camera, args.model)
    except (OSError, ValueError) as error:
        messagebox.showerror("Zona trotoar tidak bisa dimuat", str(error))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
