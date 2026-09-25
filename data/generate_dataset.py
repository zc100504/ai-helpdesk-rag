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
    ":generateContent?key=" + GEMINI_KEY
)

# ── Category config ──────────────────────
CATEGORIES = [
    # Infrastruktur dan Pemukiman Desa
    # (2 originals merged -> 500 each = 1000)
    {
        "category": "Infrastruktur dan Inovasi Desa",
        "pic": "Kasi Pelayanan",
        "target": 500,
        "priorities": {"darurat":40,"tinggi":110,
                       "sedang":200,"rendah":150}
    },
    {
        "category": "Kawasan Pemukiman Desa Aman dan Nyaman",
        "pic": "Kasi Pelayanan",
        "target": 500,
        "priorities": {"darurat":35,"tinggi":105,
                       "sedang":208,"rendah":152}
    },

    # Air Bersih (single -> 1000)
    {
        "category": "Desa Layak Air Bersih dan Sanitasi",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {"darurat":75,"tinggi":210,
                       "sedang":415,"rendah":300}
    },

    # Energi (single -> 1000)
    {
        "category": "Desa Berenergi Bersih dan Terbarukan",
        "pic": "Kasi Pelayanan",
        "target": 1000,
        "priorities": {"darurat":50,"tinggi":200,
                       "sedang":425,"rendah":325}
    },

    # Lingkungan Hidup (4 merged) → 250 each = 1000
    {
        "category": "Konsumsi dan Produksi Desa Sadar Lingkungan",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":15,"tinggi":50,
                       "sedang":110,"rendah":75}
    },
    {
        "category": "Desa Tanggap Pertumbuhan Iklim",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":15,"tinggi":50,
                       "sedang":110,"rendah":75}
    },
    {
        "category": "Desa Peduli Lingkungan Laut",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":10,"tinggi":45,
                       "sedang":115,"rendah":80}
    },
    {
        "category": "Desa Peduli Lingkungan Darat",
        "pic": "Kasi Pelayanan",
        "target": 250,
        "priorities": {"darurat":10,"tinggi":45,
                       "sedang":115,"rendah":80}
    },

    # Kesehatan (3 merged) → 333/334 each = 1000
    {
        "category": "Desa Sehat dan Sejahtera",
        "pic": "Kasi Kesejahteraan",
        "target": 333,
        "priorities": {"darurat":20,"tinggi":66,
                       "sedang":147,"rendah":100}
    },
    {
        "category": "Desa Tanpa Kemiskinan",
        "pic": "Kasi Kesejahteraan",
        "target": 333,
        "priorities": {"darurat":20,"tinggi":66,
                       "sedang":147,"rendah":100}
    },
    {
        "category": "Desa Tanpa Kelaparan",
        "pic": "Kasi Kesejahteraan",
        "target": 334,
        "priorities": {"darurat":20,"tinggi":67,
                       "sedang":147,"rendah":100}
    },

    # Tata Kelola (2 merged) → 500 each = 1000
    {
        "category": "Desa Damai Berkeadilan",
        "pic": "Kasi Pemerintahan",
        "target": 500,
        "priorities": {"darurat":25,"tinggi":100,
                       "sedang":220,"rendah":155}
    },
    {
        "category": "Desa Tanpa Kesenjangan",
        "pic": "Kasi Pemerintahan",
        "target": 500,
        "priorities": {"darurat":20,"tinggi":95,
                       "sedang":225,"rendah":160}
    },

    # Ekonomi (2 merged) → 500 each = 1000
    {
        "category": "Pertumbuhan Ekonomi Desa Merata",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":20,"tinggi":95,
                       "sedang":225,"rendah":160}
    },
    {
        "category": "Kemitraan untuk Pembangunan Desa",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":20,"tinggi":95,
                       "sedang":225,"rendah":160}
    },

    # Pendidikan (2 merged) → 500 each = 1000
    {
        "category": "Pendidikan Desa Berkualitas",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":25,"tinggi":97,
                       "sedang":220,"rendah":158}
    },
    {
        "category": "Keterlibatan Perempuan Desa",
        "pic": "Sekretaris Desa",
        "target": 500,
        "priorities": {"darurat":15,"tinggi":90,
                       "sedang":230,"rendah":165}
    },

    # Kelembagaan (single -> 1000)
    {
        "category": "Kelembagaan Desa Dinamis dan Budaya Adaptif",
        "pic": "Sekretaris Desa",
        "target": 1000,
        "priorities": {"darurat":30,"tinggi":170,
                       "sedang":450,"rendah":350}
    },
]
# Verify totals:
# Infrastruktur dan Pemukiman: 500+500 = 1000
# Air Bersih: 1000
# Energi: 1000
# Lingkungan Hidup: 250x4 = 1000
# Kesehatan: 333+333+334 = 1000
# Tata Kelola: 500+500 = 1000
# Ekonomi: 500+500 = 1000
# Pendidikan: 500+500 = 1000
# Kelembagaan: 1000
# Total original: 9000 rows
# After apply_mapping: 9 x 1000 = 9000

VALID_CATEGORIES = {cat['category']
                    for cat in CATEGORIES}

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
        "name": "Teks Terjemahan (Tamu Asing)",
        "age": 30,
        "job": "wisatawan asing yang keluhannya "
               "diterjemahkan ke Bahasa Indonesia",
        "education": "university",
        "background": "Representasi keluhan tamu "
                      "asing yang sudah diterjemahkan "
                      "oleh sistem AI ke Bahasa "
                      "Indonesia formal. Kosakata "
                      "lebih formal dan struktur "
                      "kalimat lebih kaku dari "
                      "penutur asli Indonesia.",
        "language": "id",
        "style": "bahasa Indonesia formal dan kaku, "
                 "terkesan diterjemahkan, kalimat "
                 "panjang dengan struktur pasif, "
                 "tidak ada singkatan atau dialek, "
                 "kosakata formal seperti: pasokan air, "
                 "akomodasi, terputus-putus, "
                 "memerlukan perhatian segera, "
                 "infrastruktur jalan, fasilitas umum",
        "example": "Pasokan air di tempat saya "
                   "menginap telah mengalami "
                   "gangguan selama dua hari "
                   "terakhir. Kondisi ini sangat "
                   "mengganggu aktivitas sehari-hari "
                   "dan memerlukan perhatian segera "
                   "dari pihak pemerintah desa."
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


def call_gemini(prompt: str,
                retries: int = 3) -> str:
    """Call Gemini API with retry on 429."""
    for attempt in range(retries):
        try:
            resp = requests.post(
                GEMINI_URL,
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
