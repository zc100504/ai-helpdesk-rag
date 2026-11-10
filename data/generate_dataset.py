import os
import sys
import json
import time
import random as _random
import pandas as pd
import requests
from pathlib import Path
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

load_dotenv()

GEMINI_KEY = os.getenv('GEMINI_API_KEY')
GEMINI_URL = (
    "https://generativelanguage.googleapis.com"
    "/v1beta/models/gemini-3.5-flash-lite"
    ":generateContent"
)

# ── Category config ──────────────────────
# Targets top up ONLY the darurat/tinggi gaps
# computed against the trimmed CSV (6745 rows).
# sedang/rendah are set to 0 so scale_priorities()
# generates nothing for them — target = current
# total + darurat_gap + tinggi_gap for each
# original category (see generate_dataset gap
# analysis for the source counts).
CATEGORIES = [
    {
        "category": "Infrastruktur dan Inovasi Desa",
        "pic": "Kasi Pelayanan",
        "target": 502,
        "priorities": {
            "darurat": 85,
            "tinggi":  15,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Kawasan Pemukiman Desa Aman dan Nyaman",
        "pic": "Kasi Pelayanan",
        "target": 498,
        "priorities": {
            "darurat": 89,
            "tinggi":  16,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Layak Air Bersih dan Sanitasi",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {
            "darurat": 175,
            "tinggi":  40,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Berenergi Bersih dan Terbarukan",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {
            "darurat": 199,
            "tinggi":  49,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Konsumsi dan Produksi Desa Sadar Lingkungan",
        "pic": "Kasi Pelayanan",
        "target": 251,
        "priorities": {
            "darurat": 48,
            "tinggi":  10,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Tanggap Pertumbuhan Iklim",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {
            "darurat": 48,
            "tinggi":  13,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Peduli Lingkungan Laut",
        "pic": "Kasi Pelayanan",
        "target": 246,
        "priorities": {
            "darurat": 53,
            "tinggi":  18,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Peduli Lingkungan Darat",
        "pic": "Kasi Pelayanan",
        "target": 257,
        "priorities": {
            "darurat": 53,
            "tinggi":  18,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Sehat dan Sejahtera",
        "pic": "Kasi Kesejahteraan",
        "target": 339,
        "priorities": {
            "darurat": 64,
            "tinggi":  17,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Tanpa Kemiskinan",
        "pic": "Kasi Kesejahteraan",
        "target": 326,
        "priorities": {
            "darurat": 64,
            "tinggi":  15,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Tanpa Kelaparan",
        "pic": "Kasi Kesejahteraan",
        "target": 339,
        "priorities": {
            "darurat": 64,
            "tinggi":  15,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Damai Berkeadilan",
        "pic": "Kasi Pemerintahan",
        "target": 506,
        "priorities": {
            "darurat": 100,
            "tinggi":  25,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Desa Tanpa Kesenjangan",
        "pic": "Kasi Pemerintahan",
        "target": 494,
        "priorities": {
            "darurat": 105,
            "tinggi":  23,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Pertumbuhan Ekonomi Desa Merata",
        "pic": "Sekretaris Desa",
        "target": 510,
        "priorities": {
            "darurat": 105,
            "tinggi":  30,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Kemitraan untuk Pembangunan Desa",
        "pic": "Sekretaris Desa",
        "target": 490,
        "priorities": {
            "darurat": 105,
            "tinggi":  29,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Pendidikan Desa Berkualitas",
        "pic": "Sekretaris Desa",
        "target": 505,
        "priorities": {
            "darurat": 100,
            "tinggi":  28,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Keterlibatan Perempuan Desa",
        "pic": "Sekretaris Desa",
        "target": 495,
        "priorities": {
            "darurat": 110,
            "tinggi":  35,
            "sedang":  0,
            "rendah":  0
        }
    },
    {
        "category": "Kelembagaan Desa Dinamis dan Budaya Adaptif",
        "pic": "Sekretaris Desa",
        "target": 1000,
        "priorities": {
            "darurat": 220,
            "tinggi":  80,
            "sedang":  0,
            "rendah":  0
        }
    },
]

VALID_CATEGORIES = {cat['category']
                    for cat in CATEGORIES}

VALID_PRIORITIES = {'darurat', 'tinggi',
                    'sedang', 'rendah'}
VALID_PICS = {
    'Kasi Pelayanan',
    'Kasi Kesejahteraan',
    'Kasi Pemerintahan',
    'Sekretaris Desa'
}

# Real Desa Punggul context
LOCATIONS = [
    "Banjar Kelodan", "Banjar Tengah", "Banjar Kaja",
    "Banjar Kelod", "Jalan Raya Punggul",
    "Jalan Raya Abiansemal", "Gang Nyoman",
    "Gang Ketut", "Punggul", "Sempidi",
    "Blahkiuh", "Darmasaba", "Bongkasa",
    "Mengwi", "Sangeh", "Sibangkaja"
]

PERSONAS = [
    {
        "name": "Pak Wayan Suardika",
        "age": 52,
        "job": "petani",
        "education": "tidak tamat SD",
        "background": "Warga asli Banjar Kelodan, "
                      "Desa Punggul. Petani padi "
                      "yang sudah tinggal di sini "
                      "sejak lahir.",
        "language": "id",
        "style": "sangat informal, kalimat sangat "
                 "pendek, tanpa tanda baca, "
                 "menyebut perbekel/pak perbekel "
                 "untuk kepala desa, terkadang "
                 "pakai kata Bali seperti suksma",
        "example": "pak perbekel tolong jalan di "
                   "banjar kelodan rusak parah "
                   "udah lama tdk diperbaiki "
                   "bahaya buat motor suksma"
    },
    {
        "name": "Ni Kadek Sari",
        "age": 35,
        "job": "pedagang pasar",
        "education": "SMP",
        "background": "Pedagang di pasar lokal, "
                      "tinggal di Banjar Tengah. "
                      "Sangat bergantung pada "
                      "infrastruktur desa untuk "
                      "usahanya.",
        "language": "id",
        "style": "informal, pakai singkatan "
                 "(yg, tdk, lg, d, utk), "
                 "menyebut dampak ke usaha/keluarga, "
                 "kadang typo ringan",
        "example": "selamat pagi bu mau lapor "
                   "air mati lg di banjar tengah "
                   "udah 2 hari dagangan saya "
                   "jd tdk bisa cuci tolong y"
    },
    {
        "name": "I Made Yoga Pratama",
        "age": 22,
        "job": "mahasiswa Universitas Warmadewa",
        "education": "S1 (sedang kuliah)",
        "background": "Mahasiswa dari Desa Punggul "
                      "yang kuliah di Denpasar. "
                      "Sering kunjungi desa saat "
                      "akhir pekan. Melek digital.",
        "language": "id",
        "style": "semi-formal, bahasa Indonesia "
                 "baik tapi santai, kalimat lebih "
                 "panjang dan detail, kadang sebut "
                 "konteks digital desa",
        "example": "Selamat siang, saya warga "
                   "Desa Punggul yang sedang kuliah "
                   "di Warmadewa. Ingin melaporkan "
                   "kondisi jalan di depan kantor "
                   "desa yang sudah cukup lama "
                   "tidak diperbaiki dan berbahaya"
    },
    {
        "name": "Pak I Nyoman Gede Artana",
        "age": 45,
        "job": "anggota BPD Desa Punggul",
        "education": "S1",
        "background": "Anggota Badan Permusyawaratan "
                      "Desa yang aktif mengikuti "
                      "perkembangan desa. Sering "
                      "koordinasi dengan perangkat "
                      "desa.",
        "language": "id",
        "style": "formal dan terstruktur, "
                 "menyebut peraturan atau perdes, "
                 "kalimat lengkap dengan tanda baca "
                 "yang benar, membuka dengan "
                 "Dengan hormat atau Bersama ini",
        "example": "Dengan hormat, bersama ini "
                   "kami dari BPD Desa Punggul "
                   "menyampaikan pengaduan terkait "
                   "kondisi infrastruktur di "
                   "wilayah Banjar Kaja yang "
                   "perlu mendapat perhatian segera."
    },
    {
        "name": "Mang Ketut Rena",
        "age": 71,
        "job": "petani lansia",
        "education": "tidak sekolah",
        "background": "Petani tua dari Banjar Kaja "
                      "yang jarang ke kantor desa. "
                      "Titip pesan lewat tetangga "
                      "atau cucu yang ketik untuknya.",
        "language": "id",
        "style": "sangat singkat, kosakata "
                 "sederhana sekali, dialek Bali "
                 "kuat, pakai matur suksma atau "
                 "suksma, kadang orang ketiga "
                 "karena cucu yang ketik",
        "example": "tolong air di kaja mati "
                   "sudah lama matur suksma"
    },
    {
        "name": "Luh Putu Aningsih",
        "age": 29,
        "job": "guru SD Negeri Punggul",
        "education": "S1 Pendidikan",
        "background": "Guru yang tinggal di "
                      "Banjar Kelod dan mengajar "
                      "di SDN Punggul. Peduli "
                      "terhadap keselamatan "
                      "murid-muridnya.",
        "language": "id",
        "style": "profesional tapi hangat, "
                 "menyebut dampak ke anak-anak "
                 "atau sekolah, bahasa Indonesia "
                 "baik, kalimat jelas dan sopan",
        "example": "Selamat pagi Bapak/Ibu "
                   "perangkat desa, saya guru "
                   "SDN Punggul ingin melaporkan "
                   "kondisi jalan menuju sekolah "
                   "yang berlubang dan sangat "
                   "membahayakan siswa kami "
                   "setiap pagi"
    },
    {
        "name": "James (wisatawan Australia)",
        "age": 27,
        "job": "wisatawan backpacker dari Australia",
        "education": "university",
        "background": "Wisatawan solo tinggal di "
                      "penginapan lokal dekat Desa "
                      "Punggul selama 5 hari. "
                      "Keluhan tipikal: air mati "
                      "di villa, listrik padam, "
                      "jalan rusak, sampah plastik "
                      "di area wisata Badung.",
        "language": "id",
        "style": "bahasa Indonesia formal seperti "
                 "hasil terjemahan AI, kosakata "
                 "formal: pasokan air, akomodasi, "
                 "terputus-putus, fasilitas, "
                 "infrastruktur. Kalimat lengkap "
                 "tanpa singkatan, nada langsung "
                 "dan mengharapkan solusi cepat",
        "example": "Pasokan air di akomodasi saya "
                   "telah terputus sejak kemarin "
                   "pagi. Terdapat enam tamu yang "
                   "tidak dapat mandi atau memasak. "
                   "Mohon segera ditangani."
    },
    {
        "name": "Yuki (wisatawan Jepang)",
        "age": 38,
        "job": "wisatawan keluarga dari Jepang",
        "education": "university",
        "background": "Kunjungan keluarga pertama "
                      "ke desa Bali di Badung. "
                      "Khawatir tentang kebersihan, "
                      "keselamatan jalan di area "
                      "pura, pengelolaan sampah.",
        "language": "id",
        "style": "bahasa Indonesia sangat sopan "
                 "dan formal seperti terjemahan, "
                 "kalimat panjang, nada meminta "
                 "maaf, menyebut keluarga atau "
                 "anak-anak, sangat menghormati "
                 "budaya lokal",
        "example": "Saya mohon maaf telah "
                   "merepotkan pihak desa. "
                   "Saya ingin melaporkan dengan "
                   "hormat bahwa kondisi jalan "
                   "di dekat area pura mengalami "
                   "kerusakan yang menyulitkan "
                   "keluarga kami untuk melintas "
                   "dengan aman."
    },
    {
        "name": "Elena (wisatawan Eropa)",
        "age": 33,
        "job": "pekerja remote digital nomad Eropa",
        "education": "university",
        "background": "Profesional Eropa bekerja "
                      "jarak jauh dari Bali selama "
                      "3 minggu. Keluhan tipikal: "
                      "listrik tidak stabil, "
                      "kualitas air, masalah "
                      "lingkungan pasca banjir "
                      "September 2025 di Bali.",
        "language": "id",
        "style": "bahasa Indonesia terstruktur "
                 "dan profesional seperti "
                 "terjemahan formal, menyebut "
                 "waktu dan durasi spesifik, "
                 "mengharapkan respons cepat, "
                 "nada profesional dan terorganisir",
        "example": "Kepada pemerintah Desa Punggul, "
                   "saya telah tinggal di Punggul "
                   "selama tiga minggu dan ingin "
                   "melaporkan pemadaman listrik "
                   "berulang setiap sore pukul "
                   "14.00-16.00 yang mengganggu "
                   "pekerjaan saya secara signifikan."
    },
]

REAL_SUGGESTIONS = [
    "ruang pertemuan kurang memadahi",
    "kawasan tanpa rokok di kantor perbekel",
    "koordinasi dengan pustu dan puskesmas",
    "inovasi layanan berbasis digital",
    "pembinaan BUMDesa lebih ditingkatkan",
    "posisi absen perlu ditinjau",
    "layanan lebih cepat dan responsif",
]

URGENCY_INSTRUCTIONS = {
    "darurat": """
INSTRUKSI KHUSUS UNTUK PRIORITAS DARURAT:
Teks keluhan HARUS mengandung minimal satu
kata/frasa berikut yang menunjukkan urgensi:
- segera, darurat, mendesak, kritis, bahaya,
  parah, tidak bisa menunggu, sangat urgent,
  sudah ada korban, mengancam jiwa, berbahaya,
  tolong cepat, butuh bantuan segera,
  kondisi darurat, tidak aman
Situasi harus menggambarkan ancaman nyata:
keselamatan jiwa, kesehatan kritis, atau
infrastruktur yang sangat berbahaya.
JANGAN tulis keluhan biasa dengan kata darurat
— situasinya harus benar-benar mendesak.
""",
    "tinggi": """
INSTRUKSI KHUSUS UNTUK PRIORITAS TINGGI:
Teks keluhan harus menggambarkan masalah serius
yang mempengaruhi banyak orang atau fungsi penting:
- sudah berlangsung lama (lebih dari 3 hari)
- mempengaruhi banyak warga/keluarga
- mengganggu aktivitas penting
- perlu penanganan dalam 1-3 hari
Gunakan frasa: "sudah lama", "mengganggu banyak
warga", "berdampak besar", "perlu segera".
""",
    "sedang": """
INSTRUKSI KHUSUS UNTUK PRIORITAS SEDANG:
Keluhan normal yang perlu ditangani dalam seminggu.
Mempengaruhi individu atau kelompok kecil.
Tidak mengancam keselamatan.
Gunakan frasa standar keluhan warga.
""",
    "rendah": """
INSTRUKSI KHUSUS UNTUK PRIORITAS RENDAH:
Teks HARUS berupa salah satu dari:
- Pertanyaan informasi: "ingin bertanya",
  "mohon informasi", "kapan jadwal"
- Saran/usulan: "saya sarankan", "usulan",
  "ide untuk desa"
- Permintaan non-mendesak: "jika ada waktu",
  "tidak terburu-buru", "sekedar laporan"
JANGAN tulis keluhan mendesak untuk rendah.
"""
}


def call_gemini(prompt: str,
                retries: int = 3) -> str:
    """Call Gemini API with retry on 429."""
    for attempt in range(retries):
        try:
            resp = requests.post(
                GEMINI_URL,
                headers={"x-goog-api-key": GEMINI_KEY},  # never in the URL (logs)
                json={
                    "contents": [{
                        "parts": [{"text": prompt}]
                    }],
                    "generationConfig": {
                        "temperature": 0.9,
                        "maxOutputTokens": 4000,
                    }
                },
                timeout=30
            )
            if resp.status_code == 200:
                return (resp.json()
                    ['candidates'][0]
                    ['content']['parts'][0]['text']
                    .strip())
            elif resp.status_code == 429:
                wait = (attempt + 1) * 20
                print(f"    Rate limited, "
                      f"waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"    Error {resp.status_code}")
                time.sleep(5)
        except Exception as e:
            print(f"    Exception: {e}")
            time.sleep(5)
    return ""


def generate_batch(
    category: str,
    pic: str,
    priorities: dict,
    batch_size: int = 20
) -> list[dict]:
    """Generate one batch of tickets via Gemini."""

    # Build priority instruction
    priority_list = []
    for p, count in priorities.items():
        if count > 0:
            priority_list.append(
                f"{count} dengan prioritas {p}")
    priority_str = ", ".join(priority_list)

    # Select random personas for this batch
    selected = _random.choices(PERSONAS, k=batch_size)

    persona_desc = "\n".join([
        f"- {p['name']} ({p['age']} th, "
        f"{p['job']}, pendidikan {p['education']}): "
        f"gaya {p['style']}"
        for p in selected[:4]  # show 4 examples
    ])

    persona_instruction = f"""
Gunakan variasi gaya penulisan berikut
untuk membuat data lebih beragam:
{persona_desc}

Setiap tiket harus mencerminkan gaya yang berbeda:
- Beberapa sangat informal ("pak tolong dong...")
- Beberapa formal ("Dengan hormat...")
- Beberapa dari sudut pandang tamu asing
  (gaya formal terjemahan, bukan bahasa Inggris)
- Panjang bervariasi: 15-60 kata
"""

    # Concatenate urgency vocabulary rules for every
    # priority present in this batch (a batch mixes
    # multiple priorities, so there is no single
    # `priority` to key off — apply all that appear)
    urgency_instruction = "".join(
        URGENCY_INSTRUCTIONS.get(p, "")
        for p, count in priorities.items()
        if count > 0
    )

    prompt = f"""Kamu adalah generator data
pelatihan untuk sistem helpdesk Desa Punggul,
Badung, Bali, Indonesia.

Hasilkan tepat {batch_size} tiket pengaduan
warga yang realistis dalam Bahasa Indonesia.

Kategori: {category}
PIC yang bertanggung jawab: {pic}
Distribusi prioritas yang harus diikuti:
{priority_str}

Lokasi nyata yang bisa digunakan:
{', '.join(LOCATIONS)}

Referensi gaya penulisan nyata dari warga
Desa Punggul:
{chr(10).join('- ' + s for s in REAL_SUGGESTIONS)}
{persona_instruction}
{urgency_instruction}
Aturan penting:
1. Semua teks dalam Bahasa Indonesia
2. Variasikan gaya penulisan:
   - Formal: "Dengan hormat, saya warga..."
   - Semi-formal: "Selamat pagi, mohon bantuan..."
   - Informal: "Pak/Bu, mau lapor nih..."
   - Sangat informal/dialek: "Tolong dong..."
3. Gunakan lokasi nyata di atas
4. Minimum 15 kata, maksimum 60 kata per tiket
5. Setiap tiket harus unik dan berbeda
6. Sesuaikan isi dengan kategori dan prioritas:
   - darurat: ancaman keselamatan mendesak
   - tinggi: masalah serius dampak besar
   - sedang: masalah normal perlu ditangani
   - rendah: saran atau pertanyaan informasi
7. Sertakan detail spesifik: lokasi, durasi,
   dampak, nama banjar/jalan

Kembalikan HANYA array JSON tanpa penjelasan:
[
  {{
    "text": "teks pengaduan di sini",
    "category": "{category}",
    "priority": "tinggi",
    "pic": "{pic}"
  }}
]

Pastikan total ada tepat {batch_size} objek
dalam array dan distribusi prioritas sesuai.
"""

    raw = call_gemini(prompt)
    if not raw:
        return []

    # Parse JSON — handle markdown code blocks
    raw = raw.strip()
    if raw.startswith('```'):
        lines = raw.split('\n')
        raw = '\n'.join(lines[1:-1])

    try:
        data = json.loads(raw)
        if isinstance(data, list):
            # Validate each row
            valid = []
            for item in data:
                if (isinstance(item, dict) and
                    'text' in item and
                    'category' in item and
                    'priority' in item and
                    'pic' in item and
                    len(item['text'].split()) >= 10):
                    valid.append(item)

            # Reject rows with invalid category names
            valid = [
                item for item in valid
                if item.get('category') in VALID_CATEGORIES
            ]

            # Reject rows with invalid priority
            valid = [
                item for item in valid
                if item.get('priority') in VALID_PRIORITIES
            ]

            # Reject rows with invalid PIC
            valid = [
                item for item in valid
                if item.get('pic') in VALID_PICS
            ]

            # Remove unexpected keys
            valid = [
                {k: v for k, v in item.items()
                 if k in {'text', 'category', 'priority', 'pic'}}
                for item in valid
            ]
            return valid
    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        print(f"    Raw: {raw[:200]}")

    return []


def scale_priorities(priorities: dict, needed: int) -> dict:
    """Proportionally scale a priority distribution to sum to `needed`."""
    original_total = sum(priorities.values())
    if needed <= 0 or original_total == 0:
        return {p: 0 for p in priorities}

    raw = {p: needed * v / original_total
           for p, v in priorities.items()}
    scaled = {p: int(raw[p]) for p in raw}
    remainder = needed - sum(scaled.values())

    # Give leftover rows to the priorities with the largest fractional part
    fracs = sorted(
        raw.items(),
        key=lambda x: x[1] - int(x[1]),
        reverse=True
    )
    i = 0
    while remainder > 0:
        p = fracs[i % len(fracs)][0]
        scaled[p] += 1
        remainder -= 1
        i += 1

    return scaled


def generate_category_rows(
    category: str,
    pic: str,
    target: int,
    priorities: dict
) -> list[dict]:
    """Generate `target` rows for one category, honoring the priority mix."""
    cat_rows = []
    batch_size = 20
    attempts = 0
    max_attempts = (target // batch_size + 3) * 2

    while (len(cat_rows) < target and
           attempts < max_attempts):
        remaining = target - len(cat_rows)
        current_batch = min(
            batch_size, remaining + 5)

        # Adjust priorities for remaining rows
        current_priorities = {}
        generated_by_priority = {}
        for p in priorities:
            generated_by_priority[p] = sum(
                1 for r in cat_rows
                if r.get('priority') == p)

        for p, total_needed in priorities.items():
            already = generated_by_priority.get(
                p, 0)
            still_needed = max(
                0, total_needed - already)
            current_priorities[p] = still_needed

        batch = generate_batch(
            category, pic,
            current_priorities,
            current_batch
        )

        if batch:
            cat_rows.extend(batch)
            print(f"  Generated {len(cat_rows)}"
                  f"/{target} rows...")
        else:
            print(f"  Batch failed, retrying...")

        attempts += 1
        time.sleep(5)  # Rate limit buffer

    # Trim to exact target
    return cat_rows[:target]


def generate_all() -> pd.DataFrame:
    """Generate all rows from scratch."""
    all_rows = []
    total_target = sum(
        c['target'] for c in CATEGORIES)

    print(f"Generating {total_target} rows "
          f"across {len(CATEGORIES)} categories")
    print("=" * 50)

    for cat_config in CATEGORIES:
        category = cat_config['category']
        pic = cat_config['pic']
        target = cat_config['target']
        priorities = cat_config['priorities']

        print(f"\n[{category}]")
        print(f"  Target: {target} rows")

        cat_rows = generate_category_rows(
            category, pic, target, priorities)
        all_rows.extend(cat_rows)
        print(f"  ✓ Completed: {len(cat_rows)} rows")

    return pd.DataFrame(all_rows)


def generate_incremental(existing_df: pd.DataFrame) -> pd.DataFrame:
    """Top up each category to its configured target, generating only
    the additional rows needed. Returns just the new rows (not the
    existing ones)."""
    new_rows = []
    total_needed = 0

    print("Topping up existing dataset to new targets")
    print("=" * 50)

    for cat_config in CATEGORIES:
        category = cat_config['category']
        pic = cat_config['pic']
        target = cat_config['target']
        priorities = cat_config['priorities']

        existing_count = int(
            (existing_df['category'] == category).sum())
        needed = target - existing_count

        print(f"\n[{category}]")
        print(f"  Existing: {existing_count}, "
              f"Target: {target}, Needed: {max(0, needed)}")

        if needed <= 0:
            print(f"  ✓ Already at target, skipping")
            continue

        total_needed += needed
        needed_priorities = scale_priorities(priorities, needed)
        cat_rows = generate_category_rows(
            category, pic, needed, needed_priorities)
        new_rows.extend(cat_rows)
        print(f"  ✓ Completed: {len(cat_rows)} new rows")

    print(f"\nTotal new rows generated: {len(new_rows)} "
          f"(needed: {total_needed})")

    return pd.DataFrame(new_rows)


def verify_dataset(df: pd.DataFrame):
    """Print verification stats."""
    print("\n" + "=" * 50)
    print("DATASET VERIFICATION")
    print("=" * 50)
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Null values: {df.isnull().sum().to_dict()}")
    print()
    print("Category distribution:")
    print(df['category'].value_counts().to_string())
    print()
    print("Priority distribution:")
    print(df['priority'].value_counts().to_string())
    print()
    print("PIC distribution:")
    print(df['pic'].value_counts().to_string())
    print()
    print("Sample rows:")
    for i, row in df.sample(5).iterrows():
        print(f"\n  Category: {row['category']}")
        print(f"  Priority: {row['priority']}")
        print(f"  PIC: {row['pic']}")
        print(f"  Text: {row['text'][:100]}...")


if __name__ == "__main__":
    # Create output directory
    Path("data").mkdir(exist_ok=True)
    output_path = Path("data/training_data.csv")

    print("Desa Punggul ML Training Data Generator")
    print("Using Gemini API for natural language")
    print("=" * 50)

    if output_path.exists():
        # Existing dataset found — top up to new targets and append
        existing_df = pd.read_csv(output_path)
        print(f"Loaded existing dataset: "
              f"{len(existing_df)} rows")

        new_df = generate_incremental(existing_df)
        df = pd.concat(
            [existing_df, new_df], ignore_index=True)
    else:
        # No existing dataset — generate everything from scratch
        df = generate_all()

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=['text'])
    after = len(df)
    if before != after:
        print(f"\nRemoved {before-after} duplicates")

    # Save
    df.to_csv(output_path, index=False,
              encoding='utf-8')
    print(f"\n✓ Saved to {output_path}")

    # Verify
    verify_dataset(df)
