"""ZIP'ten okuma ve QR çözme (implementation.md §13.4). PNG'ler diske açılmaz."""
import zipfile
from pathlib import PurePosixPath, PureWindowsPath

import cv2
import numpy as np
import pandas as pd


def read_qr_csv(zip_path):
    """ZIP içindeki indeks CSV'sini ve PNG listesini döndürür (keep_default_na=False zorunlu)."""
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        csv_name = next(n for n in names if n.lower().endswith(".csv"))
        pngs = [n for n in names if n.lower().endswith(".png")]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
    return df, pngs


def _key(parts):
    return "/".join(x.lower() for x in parts[-3:])          # <klasör>/qrs/<dosya>


def member_index(pngs) -> dict:
    """anahtar -> ZIP içi tam yol. Benign ZIP hem QR_All_benign/qrs hem QR_All_Malicious/qrs içerir ve dosya adları
    çakışır (benign_XXXXXX.png); bu yüzden anahtar yalnızca dosya adı DEĞİL, son 3 yol bileşenidir."""
    return {_key(PurePosixPath(n).parts): n for n in pngs}


def csv_key(qr_path: str) -> str:
    r"""CSV'deki 'Output\QR_All_benign\qrs\benign_000001.png' (\ veya / ayırıcılı) -> member_index anahtarı."""
    return _key(PureWindowsPath(qr_path.replace("/", "\\")).parts)


def csv_basename(qr_path: str) -> str:
    return PureWindowsPath(qr_path).name


def estimate_qr_version(gray):
    """Görüntüdeki modül sayısından QR versiyonu: bbox(koyu) / modül boyutu (bitiş deseni 7 modül)."""
    try:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ys, xs = np.where(bw > 0)
        if len(xs) == 0:
            return 0
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        row = bw[y0, x0:x1] > 0
        run = np.argmin(row) if not row.all() else len(row)   # ilk koyu koşunun uzunluğu = 7 modül
        if run <= 0:
            return 0
        mod = run / 7.0
        modules = int(round((x1 - x0) / mod))
        v = (modules - 17) / 4
        return int(round(v)) if 1 <= v <= 40 else 0
    except Exception:
        return 0


class QRDecoder:
    """OpenCV -> WeChat -> zxing-cpp kademeli çözücü."""

    def __init__(self, wechat_models=None):
        self.cv = cv2.QRCodeDetector()
        self.wc = None
        if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            try:
                self.wc = cv2.wechat_qrcode_WeChatQRCode(*(wechat_models or ()))
            except Exception:
                self.wc = None
        try:
            import zxingcpp
            self.zx = zxingcpp
        except ImportError:
            self.zx = None

    def decode(self, gray):
        # Not: Bazı QR yükleri geçerli UTF-8 olmayan bayt içerir; OpenCV/WeChat çözücüleri bunu
        # str'e çevirirken UnicodeDecodeError fırlatabilir. Bu çözücü kademeli olduğu için her
        # aşamada bu hata (ve beklenmedik hatalar) yakalanıp bir sonraki çözücüye düşülür; hiçbir
        # tek görüntü tüm çözme adımını çökertemez. Başarılı çözmelerin davranışı değişmez.
        try:
            txt, _, _ = self.cv.detectAndDecode(gray)
        except (cv2.error, UnicodeDecodeError, Exception):
            txt = ""
        if txt:
            return txt, "opencv"
        if self.wc is not None:
            try:
                res, _ = self.wc.detectAndDecode(gray)
                if res and res[0]:
                    return res[0], "wechat"
            except (cv2.error, UnicodeDecodeError, Exception):
                pass
        if self.zx is not None:
            try:
                r = self.zx.read_barcodes(gray, formats=self.zx.BarcodeFormat.QRCode)
                if r and r[0].text:
                    return r[0].text, "zxing"
            except (cv2.error, UnicodeDecodeError, Exception):
                pass
        return None, "fail"


_Z, _DEC = None, None


def init_worker(zip_path):
    global _Z, _DEC
    _Z, _DEC = zipfile.ZipFile(zip_path), QRDecoder()


def decode_one(args):
    sample_id, member = args
    # Son emniyet: tek bir bozuk/okunamayan görüntü asla tüm multiprocessing havuzunu çökertmesin.
    # Beklenmedik her hata "error" satırı olarak döner; sample_id tamamlanmış sayılır (checkpoint'e
    # yazılır) ve yeniden çalıştırmada aynı görüntüde tekrar takılmayız. Downstream bunu "fail" gibi işler.
    try:
        img = cv2.imdecode(np.frombuffer(_Z.read(member), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return sample_id, None, "unreadable", 0, 0, 0
        txt, how = _DEC.decode(img)
        return sample_id, txt, how, estimate_qr_version(img), img.shape[0], img.shape[1]
    except Exception:
        return sample_id, None, "error", 0, 0, 0


def load_resized(args, size=224):
    """Önbellek için: ZIP -> gri -> INTER_AREA ile size×size uint8.
    Tek bir bozuk görüntü önbellek adımını çökertmesin diye hata halinde beyaz (boş) kare döner."""
    i, member = args
    try:
        img = cv2.imdecode(np.frombuffer(_Z.read(member), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return i, np.full((size, size), 255, np.uint8)
        return i, cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    except Exception:
        return i, np.full((size, size), 255, np.uint8)


def read_gray(zf, member):
    return cv2.imdecode(np.frombuffer(zf.read(member), np.uint8), cv2.IMREAD_GRAYSCALE)
