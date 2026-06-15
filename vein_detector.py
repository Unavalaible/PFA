#!/usr/bin/env python3
"""
=============================================================================
  DÉTECTEUR DE VEINES PAR SPECTROPHOTOMÉTRIE IR - Raspberry Pi
  Utilise LEDs IR 850nm + Caméra Infrarouge
=============================================================================
  Auteur   : Votre projet
  Principe : L'hémoglobine dans le sang absorbe la lumière IR 850nm
              => les veines apparaissent SOMBRES sur fond clair
  Hardware : Raspberry Pi + LEDs IR 850nm + Caméra PiNoIR / Caméra USB IR
=============================================================================
"""

import cv2
import numpy as np
import time
import json
import os
import sys
from datetime import datetime

# ─────────────────────────────────────────────
#  Tentative d'import picamera2 (Raspberry Pi)
#  Si absent, on utilise OpenCV (webcam USB IR)
# ─────────────────────────────────────────────
try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
    print("[INFO] PiCamera2 détectée → utilisation de la caméra PiNoIR")
except ImportError:
    PICAMERA_AVAILABLE = False
    print("[INFO] PiCamera2 non trouvée → utilisation caméra USB (OpenCV)")

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("[INFO] RPi.GPIO non trouvé → LEDs IR non contrôlées par GPIO")


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION MATÉRIELLE
# ══════════════════════════════════════════════════════════════════════════════
IR_LED_GPIO_PIN = 18          # Pin BCM pour contrôle des LEDs IR (PWM)
CAMERA_INDEX    = 0           # Index caméra USB si PiCamera indisponible
FRAME_WIDTH     = 640
FRAME_HEIGHT    = 480
FPS             = 30
OUTPUT_DIR      = "vein_captures"

# ══════════════════════════════════════════════════════════════════════════════
#  PARAMÈTRES DE TRAITEMENT D'IMAGE
# ══════════════════════════════════════════════════════════════════════════════
class VeinConfig:
    # CLAHE – amélioration du contraste adaptatif
    CLAHE_CLIP_LIMIT    = 3.0
    CLAHE_TILE_GRID     = (8, 8)

    # Filtre gaussien
    GAUSSIAN_KSIZE      = (5, 5)
    GAUSSIAN_SIGMA      = 0

    # Seuillage adaptatif
    ADAPTIVE_BLOCK_SIZE = 11
    ADAPTIVE_C          = 2

    # Morphologie
    MORPH_KERNEL_SIZE   = (3, 3)
    MORPH_ITERATIONS    = 1

    # Filtrage des contours
    MIN_CONTOUR_AREA    = 100
    MAX_CONTOUR_AREA    = 50000

    # Colormap de visualisation
    COLORMAP            = cv2.COLORMAP_JET   # ou COLORMAP_INFERNO, BONE

    # Blend original + visualisation
    BLEND_ALPHA         = 0.6


# ══════════════════════════════════════════════════════════════════════════════
#  CONTRÔLE LED IR (GPIO)
# ══════════════════════════════════════════════════════════════════════════════
class IRLEDController:
    def __init__(self, pin=IR_LED_GPIO_PIN):
        self.pin  = pin
        self.pwm  = None
        self.duty = 100  # % luminosité

        if GPIO_AVAILABLE:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.pin, GPIO.OUT)
            self.pwm = GPIO.PWM(self.pin, 1000)  # 1kHz
            self.pwm.start(self.duty)
            print(f"[LED] LEDs IR activées sur GPIO {self.pin} @ {self.duty}% duty")

    def set_brightness(self, percent):
        self.duty = max(0, min(100, percent))
        if self.pwm:
            self.pwm.ChangeDutyCycle(self.duty)

    def cleanup(self):
        if self.pwm:
            self.pwm.stop()
        if GPIO_AVAILABLE:
            GPIO.cleanup()
            print("[LED] GPIO nettoyé")


# ══════════════════════════════════════════════════════════════════════════════
#  CAMÉRA
# ══════════════════════════════════════════════════════════════════════════════
class CameraManager:
    def __init__(self):
        self.picam = None
        self.cap   = None
        self._init_camera()

    def _init_camera(self):
        if PICAMERA_AVAILABLE:
            self.picam = Picamera2()
            config = self.picam.create_preview_configuration(
                main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}
            )
            self.picam.configure(config)
            self.picam.start()
            time.sleep(2)
            print("[CAM] PiCamera2 initialisée")
        else:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, FPS)
            if not self.cap.isOpened():
                raise RuntimeError("Impossible d'ouvrir la caméra. Vérifiez la connexion.")
            print("[CAM] Caméra USB initialisée")

    def read_frame(self):
        if self.picam:
            frame = self.picam.capture_array()
            return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif self.cap:
            return self.cap.read()
        return False, None

    def release(self):
        if self.picam:
            self.picam.stop()
        if self.cap:
            self.cap.release()


# ══════════════════════════════════════════════════════════════════════════════
#  TRAITEMENT D'IMAGE – DÉTECTION DES VEINES
# ══════════════════════════════════════════════════════════════════════════════
class VeinProcessor:
    def __init__(self, cfg: VeinConfig):
        self.cfg   = cfg
        self.clahe = cv2.createCLAHE(
            clipLimit   = cfg.CLAHE_CLIP_LIMIT,
            tileGridSize= cfg.CLAHE_TILE_GRID
        )

    # ──────────────────────────────────────────
    #  Pipeline principal
    # ──────────────────────────────────────────
    def process(self, frame):
        """
        Retourne un dict contenant toutes les images intermédiaires
        et les paramètres spectrophotométriques extraits.
        """
        cfg = self.cfg

        # 1. Conversion en niveaux de gris (canal R ou luminosité)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2. Amélioration du contraste (CLAHE)
        enhanced = self.clahe.apply(gray)

        # 3. Inversion (les veines IR sont sombres → on les rend claires)
        inverted = cv2.bitwise_not(enhanced)

        # 4. Filtre Gaussien – réduction du bruit
        blurred = cv2.GaussianBlur(inverted, cfg.GAUSSIAN_KSIZE, cfg.GAUSSIAN_SIGMA)

        # 5. Seuillage adaptatif pour isoler les veines
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            cfg.ADAPTIVE_BLOCK_SIZE,
            cfg.ADAPTIVE_C
        )

        # 6. Morphologie – fermeture pour relier les segments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, cfg.MORPH_KERNEL_SIZE)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel,
                                  iterations=cfg.MORPH_ITERATIONS)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel,
                                  iterations=cfg.MORPH_ITERATIONS)

        # 7. Détection des contours
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        # 8. Filtrage des contours par aire
        valid_contours = [c for c in contours
                          if cfg.MIN_CONTOUR_AREA < cv2.contourArea(c) < cfg.MAX_CONTOUR_AREA]

        # 9. Masque des veines
        vein_mask = np.zeros_like(gray)
        cv2.drawContours(vein_mask, valid_contours, -1, 255, thickness=cv2.FILLED)

        # 10. Visualisation colorée
        colored = cv2.applyColorMap(inverted, cfg.COLORMAP)
        overlay = frame.copy()
        overlay[vein_mask > 0] = colored[vein_mask > 0]
        visualized = cv2.addWeighted(frame, 1 - cfg.BLEND_ALPHA,
                                     overlay, cfg.BLEND_ALPHA, 0)

        # 11. Dessin des contours en vert
        contour_img = visualized.copy()
        cv2.drawContours(contour_img, valid_contours, -1, (0, 255, 0), 1)

        # 12. Extraction des paramètres spectrophotométriques
        params = self._extract_spectro_params(gray, enhanced, vein_mask,
                                              valid_contours, frame)

        return {
            "original"       : frame,
            "gray"           : gray,
            "enhanced"       : enhanced,
            "inverted"       : inverted,
            "threshold"      : opened,
            "vein_mask"      : vein_mask,
            "visualized"     : visualized,
            "contour_display": contour_img,
            "contours"       : valid_contours,
            "params"         : params
        }

    # ──────────────────────────────────────────
    #  Extraction des paramètres
    # ──────────────────────────────────────────
    def _extract_spectro_params(self, gray, enhanced, mask, contours, frame):
        """
        Extraction de tous les paramètres dérivés de la spectrophotométrie IR.
        """
        params = {}

        # ── Intensités lumineuses ──────────────────────────────────────────
        params["intensity_mean"]    = float(np.mean(gray))
        params["intensity_std"]     = float(np.std(gray))
        params["intensity_min"]     = float(np.min(gray))
        params["intensity_max"]     = float(np.max(gray))

        # ── Absorbance (Loi de Beer-Lambert : A = log10(I0/I)) ────────────
        I0 = 255.0   # intensité incidente maximale (LED IR saturée)
        mean_I = max(params["intensity_mean"], 1.0)
        params["absorbance"]        = float(np.log10(I0 / mean_I))

        # ── Transmittance (T = I/I0 × 100%) ──────────────────────────────
        params["transmittance_pct"] = float((mean_I / I0) * 100.0)

        # ── Réflectance ───────────────────────────────────────────────────
        params["reflectance"]       = float(mean_I / I0)

        # ── Contraste (Michelson) ─────────────────────────────────────────
        Imax = float(np.max(gray))
        Imin = float(np.min(gray))
        params["contrast_michelson"] = (Imax - Imin) / (Imax + Imin + 1e-6)

        # ── Contraste RMS ─────────────────────────────────────────────────
        params["contrast_rms"]      = float(np.std(gray) / (np.mean(gray) + 1e-6))

        # ── SNR – Rapport Signal/Bruit ────────────────────────────────────
        params["snr_db"]            = float(20 * np.log10(
            (np.mean(enhanced) + 1e-6) / (np.std(enhanced) + 1e-6)))

        # ── Analyse des veines ────────────────────────────────────────────
        vein_pixels = np.sum(mask > 0)
        total_pixels = gray.shape[0] * gray.shape[1]
        params["vein_area_px"]      = int(vein_pixels)
        params["vein_area_pct"]     = float((vein_pixels / total_pixels) * 100.0)
        params["vein_count"]        = len(contours)

        # ── Profondeur estimée (heuristique, Beer-Lambert) ────────────────
        # Coefficient d'absorption Hb à 850nm ≈ 0.28 cm⁻¹
        mu_a = 0.28
        if params["absorbance"] > 0:
            params["depth_estimate_cm"] = float(params["absorbance"] / mu_a)
        else:
            params["depth_estimate_cm"] = 0.0

        # ── Saturation en oxygène approximative (SpO2) ────────────────────
        # Nécessite idéalement 2 longueurs d'onde (660nm + 940nm)
        # Ici estimation monocanal (valeur indicative uniquement)
        b_channel = frame[:, :, 0].astype(float)  # canal B ≈ proxy 660nm
        r_channel = frame[:, :, 2].astype(float)  # canal R ≈ proxy 850nm
        R_ratio   = (np.mean(r_channel) + 1e-6) / (np.mean(b_channel) + 1e-6)
        spo2_est  = 110 - 25 * R_ratio
        params["spo2_estimate_pct"] = float(np.clip(spo2_est, 85, 100))

        # ── Histogramme (distribution d'intensité) ────────────────────────
        hist, bins = np.histogram(gray.flatten(), bins=16, range=(0, 255))
        params["histogram_bins"]    = bins[:16].tolist()
        params["histogram_values"]  = hist.tolist()

        # ── Entropie de Shannon (texture/complexité) ──────────────────────
        hist_norm = hist / (hist.sum() + 1e-6)
        entropy   = -np.sum(hist_norm * np.log2(hist_norm + 1e-10))
        params["entropy_shannon"]   = float(entropy)

        # ── Paramètres des contours de veines ────────────────────────────
        if contours:
            areas       = [cv2.contourArea(c) for c in contours]
            perimeters  = [cv2.arcLength(c, True) for c in contours]
            params["vein_mean_area"]      = float(np.mean(areas))
            params["vein_max_area"]       = float(np.max(areas))
            params["vein_mean_perimeter"] = float(np.mean(perimeters))
            # Circularité moyenne (1.0 = cercle parfait)
            circularities = [4 * np.pi * a / (p**2 + 1e-6) for a, p in zip(areas, perimeters)]
            params["vein_mean_circularity"] = float(np.mean(circularities))
        else:
            params["vein_mean_area"]        = 0.0
            params["vein_max_area"]         = 0.0
            params["vein_mean_perimeter"]   = 0.0
            params["vein_mean_circularity"] = 0.0

        # ── Timestamp ────────────────────────────────────────────────────
        params["timestamp"] = datetime.now().isoformat()

        return params


# ══════════════════════════════════════════════════════════════════════════════
#  AFFICHAGE – HUD sur l'image
# ══════════════════════════════════════════════════════════════════════════════
class HUDRenderer:
    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.45
    THICKNESS  = 1
    COLOR_KEY  = (180, 255, 180)
    COLOR_VAL  = (255, 255, 100)
    BG_COLOR   = (0, 0, 0)
    BG_ALPHA   = 0.55
    LINE_H     = 18
    MARGIN     = 8

    def render(self, image, params):
        lines = [
            ("=== SPECTROPHOTOMÉTRIE IR 850nm ===", None),
            ("Intensité moyenne",    f"{params['intensity_mean']:.1f}"),
            ("Transmittance",        f"{params['transmittance_pct']:.1f} %"),
            ("Absorbance (A)",       f"{params['absorbance']:.4f}"),
            ("Réflectance",          f"{params['reflectance']:.4f}"),
            ("Contraste Michelson",  f"{params['contrast_michelson']:.4f}"),
            ("SNR",                  f"{params['snr_db']:.1f} dB"),
            ("SpO2 estimé",          f"{params['spo2_estimate_pct']:.1f} %"),
            ("Profondeur estimée",   f"{params['depth_estimate_cm']:.2f} cm"),
            ("── Veines détectées ──", None),
            ("Nombre de veines",     str(params['vein_count'])),
            ("Surface veines",       f"{params['vein_area_pct']:.2f} %"),
            ("Aire moyenne",         f"{params['vein_mean_area']:.0f} px²"),
            ("Entropie Shannon",     f"{params['entropy_shannon']:.3f}"),
        ]

        panel_w  = 260
        panel_h  = len(lines) * self.LINE_H + 2 * self.MARGIN
        overlay  = image.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), self.BG_COLOR, -1)
        cv2.addWeighted(overlay, self.BG_ALPHA, image, 1 - self.BG_ALPHA, 0, image)

        y = self.MARGIN + self.LINE_H
        for key, val in lines:
            if val is None:
                cv2.putText(image, key, (self.MARGIN, y),
                            self.FONT, self.FONT_SCALE, (100, 220, 255),
                            self.THICKNESS, cv2.LINE_AA)
            else:
                cv2.putText(image, f"{key}:", (self.MARGIN, y),
                            self.FONT, self.FONT_SCALE, self.COLOR_KEY,
                            self.THICKNESS, cv2.LINE_AA)
                cv2.putText(image, val, (175, y),
                            self.FONT, self.FONT_SCALE, self.COLOR_VAL,
                            self.THICKNESS + 1, cv2.LINE_AA)
            y += self.LINE_H

        return image


# ══════════════════════════════════════════════════════════════════════════════
#  APPLICATION PRINCIPALE
# ══════════════════════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  DÉTECTEUR DE VEINES IR – Raspberry Pi")
    print("  Longueur d'onde : 850 nm (LEDs IR)")
    print("=" * 60)
    print("\nContrôles clavier :")
    print("  [s]       → Sauvegarder l'image + paramètres JSON")
    print("  [+/-]     → Augmenter/diminuer le contraste CLAHE")
    print("  [c]       → Changer le colormap")
    print("  [h]       → Afficher/masquer le HUD")
    print("  [1..5]    → Changer le mode d'affichage")
    print("             1=Original  2=Amélioré  3=Veines  4=Overlay  5=Tout")
    print("  [ESC/q]   → Quitter\n")

    # Init matériel
    led_ctrl  = IRLEDController()
    camera    = CameraManager()
    cfg       = VeinConfig()
    processor = VeinProcessor(cfg)
    hud       = HUDRenderer()

    colormaps     = [cv2.COLORMAP_JET, cv2.COLORMAP_INFERNO,
                     cv2.COLORMAP_HOT, cv2.COLORMAP_BONE, cv2.COLORMAP_PLASMA]
    colormap_idx  = 0
    display_mode  = 4   # overlay par défaut
    show_hud      = True
    frame_count   = 0
    fps_time      = time.time()

    try:
        while True:
            ret, frame = camera.read_frame()
            if not ret or frame is None:
                print("[WARN] Frame vide – attente...")
                time.sleep(0.1)
                continue

            # Traitement
            result = processor.process(frame)
            params = result["params"]

            # Sélection du mode d'affichage
            if display_mode == 1:
                display = result["original"]
            elif display_mode == 2:
                display = cv2.cvtColor(result["enhanced"], cv2.COLOR_GRAY2BGR)
            elif display_mode == 3:
                display = cv2.cvtColor(result["vein_mask"], cv2.COLOR_GRAY2BGR)
            elif display_mode == 4:
                display = result["contour_display"]
            else:  # mode 5 : grille 2×2
                h, w = frame.shape[:2]
                orig  = cv2.resize(result["original"],     (w//2, h//2))
                enh   = cv2.resize(cv2.cvtColor(result["enhanced"], cv2.COLOR_GRAY2BGR), (w//2, h//2))
                mask  = cv2.resize(cv2.cvtColor(result["vein_mask"], cv2.COLOR_GRAY2BGR), (w//2, h//2))
                over  = cv2.resize(result["contour_display"], (w//2, h//2))
                top   = np.hstack([orig, enh])
                bot   = np.hstack([mask, over])
                display = np.vstack([top, bot])

            # FPS
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - fps_time
                fps_val = 30 / elapsed
                fps_time = time.time()
                params["fps"] = round(fps_val, 1)

            # HUD
            if show_hud and display_mode != 5:
                display = hud.render(display, params)

            # Titre de la fenêtre
            mode_names = {1:"Original", 2:"Amélioré CLAHE",
                          3:"Masque Veines", 4:"Overlay IR", 5:"Vue Complète"}
            cv2.imshow(f"Détecteur de Veines IR 850nm – {mode_names.get(display_mode,'')}", display)

            # ── Touches ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord('q')):
                break

            elif key == ord('s'):
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                img_path  = os.path.join(OUTPUT_DIR, f"veins_{ts}.png")
                json_path = os.path.join(OUTPUT_DIR, f"params_{ts}.json")
                cv2.imwrite(img_path, display)
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(params, f, indent=2, ensure_ascii=False)
                print(f"[SAVE] Image  → {img_path}")
                print(f"[SAVE] Params → {json_path}")
                print(json.dumps({k: v for k, v in params.items()
                                  if k not in ("histogram_bins","histogram_values")},
                                 indent=2, ensure_ascii=False))

            elif key == ord('+') or key == ord('='):
                cfg.CLAHE_CLIP_LIMIT = min(cfg.CLAHE_CLIP_LIMIT + 0.5, 10.0)
                processor.clahe = cv2.createCLAHE(cfg.CLAHE_CLIP_LIMIT, cfg.CLAHE_TILE_GRID)
                print(f"[CFG] CLAHE clipLimit → {cfg.CLAHE_CLIP_LIMIT}")

            elif key == ord('-'):
                cfg.CLAHE_CLIP_LIMIT = max(cfg.CLAHE_CLIP_LIMIT - 0.5, 0.5)
                processor.clahe = cv2.createCLAHE(cfg.CLAHE_CLIP_LIMIT, cfg.CLAHE_TILE_GRID)
                print(f"[CFG] CLAHE clipLimit → {cfg.CLAHE_CLIP_LIMIT}")

            elif key == ord('c'):
                colormap_idx = (colormap_idx + 1) % len(colormaps)
                cfg.COLORMAP = colormaps[colormap_idx]
                names = ["JET","INFERNO","HOT","BONE","PLASMA"]
                print(f"[CFG] Colormap → {names[colormap_idx]}")

            elif key == ord('h'):
                show_hud = not show_hud

            elif key in [ord(str(i)) for i in range(1, 6)]:
                display_mode = int(chr(key))

            elif key == ord('l'):
                new_brightness = (led_ctrl.duty + 10) % 110
                led_ctrl.set_brightness(new_brightness)
                print(f"[LED] Luminosité → {led_ctrl.duty}%")

    except KeyboardInterrupt:
        print("\n[INFO] Arrêt demandé par l'utilisateur.")
    finally:
        camera.release()
        led_ctrl.cleanup()
        cv2.destroyAllWindows()
        print("[INFO] Programme terminé proprement.")


if __name__ == "__main__":
    main()
