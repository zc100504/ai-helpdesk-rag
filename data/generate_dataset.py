"""
Generates data/training_data.csv for the ML ticket-triage model.

No API calls — every sentence is built locally from hand-written
Indonesian/English template strings, varied with place-name substitution
so every row is unique text while staying within the fixed
category -> priority / category -> PIC scheme used by the project.

Run:
    python data/generate_dataset.py
"""

import csv
from pathlib import Path

OUT_PATH = Path(__file__).parent / "training_data.csv"

# ── Fixed category -> PIC mapping (from project document) ──────────────────
CATEGORY_PIC = {
    "Desa Tanpa Kemiskinan":                        "Kasi Kesejahteraan",
    "Desa Tanpa Kelaparan":                         "Kasi Kesejahteraan",
    "Desa Sehat dan Sejahtera":                     "Kasi Kesejahteraan",
    "Pendidikan Desa Berkualitas":                  "Sekretaris Desa",
    "Keterlibatan Perempuan Desa":                  "Sekretaris Desa",
    "Desa Layak Air Bersih dan Sanitasi":           "Kasi Pelayanan",
    "Desa Berenergi Bersih dan Terbarukan":         "Kasi Pelayanan",
    "Pertumbuhan Ekonomi Desa Merata":               "Sekretaris Desa",
    "Infrastruktur dan Inovasi Desa":               "Kasi Pelayanan",
    "Desa Tanpa Kesenjangan":                       "Kasi Pemerintahan",
    "Kawasan Pemukiman Desa Aman dan Nyaman":       "Kasi Pelayanan",
    "Konsumsi dan Produksi Desa Sadar Lingkungan":  "Kasi Pelayanan",
    "Desa Tanggap Pertumbuhan Iklim":               "Kasi Pelayanan",
    "Desa Peduli Lingkungan Laut":                  "Kasi Pelayanan",
    "Desa Peduli Lingkungan Darat":                 "Kasi Pelayanan",
    "Desa Damai Berkeadilan":                       "Kasi Pemerintahan",
    "Kemitraan untuk Pembangunan Desa":             "Sekretaris Desa",
    "Kelembagaan Desa Dinamis dan Budaya Adaptif":  "Sekretaris Desa",
}

# ── Place-name pools used to vary sentences (keeps every row unique text) ──
PLACES_ID = [
    "Gang Nyoman Kajeng", "Banjar Kelodan", "Banjar Trinasa", "Banjar Tengah",
    "Banjar Dukuh", "Banjar Munduk", "dekat Pura Dalem", "dekat Pura Puseh",
    "Jalan Merdeka", "dekat balai desa", "dekat Jembatan Tukad Yeh",
    "dekat pasar desa", "Banjar Sari", "Banjar Kaja", "Dusun Delod Sema",
    "dekat SD Negeri 1 Punggul", "dekat kantor desa", "Banjar Kangin",
]
PLACES_EN = [
    "near the main temple entrance", "on the path to the rice terraces",
    "close to my homestay", "along the beach road", "near the village market",
    "on the way to the waterfall", "near the football field",
    "close to the coffee plantation", "near the river crossing",
    "at the village entrance", "near the yoga retreat",
    "along the main street", "close to the school",
]

# ── Per-category (id_templates, en_templates, id_count, en_count) ──────────
# Each template is (text_with_{p}_placeholder, priority)
CATEGORY_DATA = {

    "Desa Tanpa Kemiskinan": {
        "id": [
            ("Mohon bantuan sembako untuk keluarga kurang mampu di {p} yang terdampak PHK bulan lalu", "sedang"),
            ("Keluarga lansia sebatang kara di {p} sangat memerlukan bantuan sosial segera", "tinggi"),
            ("Usulan program bantuan modal usaha kecil untuk warga miskin di {p}", "rendah"),
            ("Ada keluarga di {p} yang rumahnya nyaris roboh dan tidak mampu memperbaiki sendiri", "tinggi"),
        ],
        "en": [
            ("A family {p} lost their income and urgently needs basic food assistance", "sedang"),
            ("I noticed an elderly resident {p} living in very poor conditions who may need help", "tinggi"),
            ("Suggestion to set up a small business support fund for low income families {p}", "rendah"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Desa Tanpa Kelaparan": {
        "id": [
            ("Stok bantuan pangan di lumbung desa {p} sudah hampir habis mohon segera diisi ulang", "tinggi"),
            ("Beberapa keluarga di {p} kesulitan pangan sejak gagal panen bulan lalu", "tinggi"),
            ("Usulan program dapur umum mingguan untuk warga lansia di {p}", "rendah"),
            ("Anak-anak di {p} terlihat kekurangan gizi mohon perhatian dari posyandu", "darurat"),
        ],
        "en": [
            ("Local farmers {p} reported a bad harvest and some families may run out of food soon", "tinggi"),
            ("I heard from villagers {p} that the community food stock is running very low", "sedang"),
            ("Suggestion to organize a community food bank {p} to help families in need", "rendah"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Desa Sehat dan Sejahtera": {
        "id": [
            ("Mohon jadwal posyandu bulan ini di {p} dipublikasikan lebih awal banyak ibu yang tidak tahu", "rendah"),
            ("Fasilitas puskesmas pembantu di {p} kekurangan obat-obatan dasar sudah dua minggu", "tinggi"),
            ("Ada wabah demam berdarah di sekitar {p} mohon fogging segera dilakukan", "darurat"),
            ("Usulan penambahan tenaga bidan desa untuk melayani warga di {p}", "sedang"),
        ],
        "en": [
            ("The public toilet {p} is broken and very dirty please fix it for visitors and residents", "sedang"),
            ("I saw a lot of mosquitoes breeding in stagnant water {p} which could spread dengue fever", "tinggi"),
            ("Suggestion to add a small first aid clinic {p} for tourists and villagers", "rendah"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Pendidikan Desa Berkualitas": {
        "id": [
            ("Usulan pengadaan perpustakaan desa di {p} untuk anak-anak agar bisa belajar dengan baik", "rendah"),
            ("Atap ruang kelas SD di {p} bocor parah setiap kali hujan mengganggu belajar mengajar", "tinggi"),
            ("Mohon bantuan seragam sekolah untuk anak yatim di {p} yang tidak mampu", "sedang"),
            ("Usulan kelas komputer gratis untuk anak-anak muda di {p}", "rendah"),
        ],
        "en": [
            ("The village school {p} needs more books and learning materials for the children", "rendah"),
            ("I noticed the school roof {p} is damaged and leaking during rain which is unsafe", "tinggi"),
            ("Suggestion to start a volunteer English class for local students {p}", "rendah"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Keterlibatan Perempuan Desa": {
        "id": [
            ("Mohon dukungan pelatihan keterampilan menjahit untuk ibu-ibu PKK di {p}", "rendah"),
            ("Usulan agar lebih banyak perempuan dilibatkan dalam rapat pengambilan keputusan di {p}", "rendah"),
            ("Kelompok ibu-ibu di {p} membutuhkan modal untuk usaha kerajinan tangan", "sedang"),
            ("Mohon diadakan pelatihan kewirausahaan khusus perempuan di Banjar {p}", "rendah"),
        ],
        "en": [
            ("Suggestion to support a women's craft cooperative {p} with small business training", "rendah"),
            ("The local women's group {p} is asking for more representation in village meetings", "rendah"),
            ("I met a group of women {p} who want funding for a handicraft workshop", "sedang"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Desa Layak Air Bersih dan Sanitasi": {
        "id": [
            ("Pipa air PDAM bocor di {p} sudah 3 hari air kotor mengalir ke jalan", "tinggi"),
            ("Air sumur warga di {p} berbau dan berwarna keruh sejak seminggu terakhir", "tinggi"),
            ("Mohon pembangunan MCK umum di {p} karena banyak warga belum punya kamar mandi layak", "sedang"),
            ("Sambungan air bersih di {p} mati total sejak kemarin warga kesulitan air", "darurat"),
        ],
        "en": [
            ("Water from the tap {p} is brown and smells bad cannot use for drinking", "tinggi"),
            ("The public water supply {p} has been cut off since yesterday and residents are worried", "darurat"),
            ("Suggestion to build a better public restroom facility {p} for cleanliness", "sedang"),
        ],
        "id_n": 12, "en_n": 5,
    },

    "Desa Berenergi Bersih dan Terbarukan": {
        "id": [
            ("Lampu PJU di jalan {p} sudah mati lebih dari seminggu berbahaya malam hari", "sedang"),
            ("Listrik di {p} sering padam tiba-tiba beberapa kali seminggu mengganggu warga", "tinggi"),
            ("Usulan pemasangan panel surya untuk penerangan jalan di {p}", "rendah"),
            ("Kabel listrik yang menjuntai rendah di {p} sangat berbahaya bagi pejalan kaki", "darurat"),
        ],
        "en": [
            ("Street lights {p} are all broken making it very unsafe to walk at night", "sedang"),
            ("The electricity {p} keeps cutting out several times a week which is frustrating", "tinggi"),
            ("Suggestion to install solar lighting {p} to save energy and improve safety", "rendah"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Pertumbuhan Ekonomi Desa Merata": {
        "id": [
            ("Usulan pembukaan pasar desa setiap hari Minggu di {p} untuk mendukung UMKM warga lokal", "rendah"),
            ("Mohon bantuan pemasaran online untuk produk kerajinan warga di {p}", "rendah"),
            ("Pedagang kecil di {p} membutuhkan tempat berjualan yang lebih layak", "sedang"),
            ("Usulan pelatihan digital marketing untuk pelaku UMKM di {p}", "rendah"),
        ],
        "en": [
            ("Suggestion to create a weekend farmers market {p} to support local small businesses", "rendah"),
            ("Local shop owners {p} need help promoting their products to tourists online", "rendah"),
            ("Small vendors {p} are asking for a proper covered stall area to sell their goods", "sedang"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Infrastruktur dan Inovasi Desa": {
        "id": [
            ("Jalan di {p} rusak parah berlubang dan banjir saat hujan deras", "tinggi"),
            ("Jembatan penghubung di {p} retak dan bergoyang saat dilewati kendaraan berat", "darurat"),
            ("Mohon perbaikan gorong-gorong yang jebol di {p} sebelum musim hujan tiba", "sedang"),
            ("Usulan pemasangan internet wifi gratis di balai desa {p} untuk warga", "rendah"),
        ],
        "en": [
            ("The road {p} has dangerous potholes that damaged my rental scooter", "tinggi"),
            ("The walking path {p} is very slippery and has no safety railing which is dangerous", "tinggi"),
            ("The bridge {p} looks cracked and unstable when vehicles cross it", "darurat"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Desa Tanpa Kesenjangan": {
        "id": [
            ("Warga difabel di {p} kesulitan akses ke balai desa tidak ada jalan yang ramah difabel", "sedang"),
            ("Keluarga di {p} merasa bantuan desa hanya diberikan ke kelompok tertentu saja mohon pemerataan", "sedang"),
            ("Mohon perhatian khusus untuk keluarga difabel di {p} yang belum terdata bantuan sosial", "tinggi"),
            ("Usulan pembangunan akses jalan ramah kursi roda menuju posyandu di {p}", "rendah"),
        ],
        "en": [
            ("I noticed there is no wheelchair access at the village hall {p} which excludes disabled residents", "sedang"),
            ("A family {p} mentioned they feel left out of village assistance programs", "sedang"),
            ("Suggestion to make public facilities {p} more accessible for elderly and disabled villagers", "rendah"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Kawasan Pemukiman Desa Aman dan Nyaman": {
        "id": [
            ("Drainase di {p} tersumbat sampah menyebabkan banjir setiap kali hujan", "tinggi"),
            ("Pemukiman padat di {p} rawan kebakaran karena kabel listrik semrawut", "darurat"),
            ("Mohon penambahan lampu penerangan di gang sempit {p} yang gelap dan rawan", "sedang"),
            ("Got di depan rumah warga {p} meluap dan menggenangi halaman setiap hujan deras", "sedang"),
        ],
        "en": [
            ("The drainage ditch {p} overflows every time it rains flooding the path", "sedang"),
            ("I noticed exposed electrical wiring {p} in a crowded residential area which looks like a fire risk", "darurat"),
            ("Suggestion to add more street lighting {p} for a safer neighborhood at night", "rendah"),
        ],
        "id_n": 12, "en_n": 5,
    },

    "Konsumsi dan Produksi Desa Sadar Lingkungan": {
        "id": [
            ("Tidak ada tempat sampah terpisah untuk organik dan plastik di {p} sampah bercampur semua", "rendah"),
            ("Pembakaran sampah plastik di {p} setiap sore mengganggu pernapasan warga sekitar", "tinggi"),
            ("Usulan program bank sampah untuk mendaur ulang plastik di {p}", "rendah"),
            ("Limbah rumah tangga dibuang sembarangan di {p} mencemari selokan warga", "sedang"),
        ],
        "en": [
            ("Suggestion to set up recycling bins {p} to separate plastic and organic waste", "rendah"),
            ("I saw people burning plastic waste {p} every evening which creates bad smelling smoke", "tinggi"),
            ("Household waste is being dumped carelessly {p} polluting the small canal there", "sedang"),
        ],
        "id_n": 11, "en_n": 6,
    },

    "Desa Tanggap Pertumbuhan Iklim": {
        "id": [
            ("Ada pohon besar di {p} rawan tumbang saat angin kencang mohon segera ditangani", "darurat"),
            ("Bencana tanah longsor kecil di lereng dekat {p} perlu penanganan segera", "darurat"),
            ("Cuaca ekstrem menyebabkan banjir bandang mendadak di {p} beberapa rumah terendam", "darurat"),
            ("Mohon sosialisasi mitigasi bencana kekeringan untuk warga di {p} musim kemarau ini", "sedang"),
        ],
        "en": [
            ("There is a large fallen tree blocking the road {p} after last night's storm", "darurat"),
            ("I noticed a small landslide on the hillside {p} that looks unstable after heavy rain", "darurat"),
            ("Flash flooding {p} affected several houses during the sudden heavy storm yesterday", "darurat"),
        ],
        "id_n": 11, "en_n": 5,
    },

    "Desa Peduli Lingkungan Laut": {
        "id": [
            ("Sampah plastik menumpuk di sungai dekat {p} sudah sangat mencemari lingkungan", "tinggi"),
            ("Nelayan setempat mengeluhkan hasil tangkapan menurun akibat pencemaran di sekitar {p}", "sedang"),
            ("Mohon pembersihan rutin sampah di aliran sungai menuju laut dekat {p}", "sedang"),
            ("Terumbu karang di sekitar {p} rusak akibat jangkar kapal wisata sembarangan", "tinggi"),
        ],
        "en": [
            ("Plastic waste is floating in the river {p} very bad for the environment and tourists", "tinggi"),
            ("Local fishermen {p} say their catch has dropped because of pollution in the water", "sedang"),
            ("I noticed coral damage {p} that seems to be caused by tourist boat anchors", "tinggi"),
        ],
        "id_n": 11, "en_n": 5,
    },

    "Desa Peduli Lingkungan Darat": {
        "id": [
            ("Penebangan pohon liar di area hutan {p} perlu ditindak sebelum semakin parah", "tinggi"),
            ("Lahan hijau di {p} mulai gundul akibat pembukaan lahan tanpa izin", "sedang"),
            ("Mohon penanaman pohon kembali di area bekas kebakaran dekat {p}", "rendah"),
            ("Satwa liar di sekitar hutan {p} mulai terganggu akibat pembangunan tanpa kajian lingkungan", "sedang"),
        ],
        "en": [
            ("Illegal dumping of construction waste near the forest area {p} is destroying the natural scenery", "sedang"),
            ("I saw trees being cut down illegally {p} which seems to be harming the local ecosystem", "tinggi"),
            ("Suggestion to start a reforestation program {p} where the land was recently cleared", "rendah"),
        ],
        "id_n": 11, "en_n": 5,
    },

    "Desa Damai Berkeadilan": {
        "id": [
            ("Perselisihan batas tanah antara dua keluarga di {p} mohon mediasi dari desa", "sedang"),
            ("Ada laporan pungutan liar oleh oknum di {p} mohon ditindaklanjuti secara transparan", "tinggi"),
            ("Konflik antar warga terkait hak pengairan sawah di {p} perlu penyelesaian adil", "sedang"),
            ("Mohon transparansi penggunaan dana desa untuk pembangunan di {p}", "rendah"),
        ],
        "en": [
            ("There is a land boundary dispute between two neighbors {p} that needs village mediation", "sedang"),
            ("I heard a report of an unofficial illegal fee being collected {p} which seems suspicious", "tinggi"),
            ("Suggestion for more transparency about how village funds are used {p}", "rendah"),
        ],
        "id_n": 11, "en_n": 5,
    },

    "Kemitraan untuk Pembangunan Desa": {
        "id": [
            ("Usulan kerja sama dengan LSM lingkungan untuk program bersih-bersih di {p}", "rendah"),
            ("Mohon desa menjajaki kemitraan dengan perusahaan swasta untuk pelatihan kerja warga {p}", "rendah"),
            ("Usulan kolaborasi dengan universitas untuk program pemberdayaan masyarakat di {p}", "rendah"),
            ("Kelompok tani di {p} ingin bermitra dengan koperasi kabupaten untuk distribusi hasil panen", "sedang"),
        ],
        "en": [
            ("Suggestion for the village to partner with an NGO for an environmental cleanup program {p}", "rendah"),
            ("I think a partnership with a local business could help fund job training {p}", "rendah"),
            ("The farmer group {p} wants to collaborate with a regional cooperative for better market access", "sedang"),
        ],
        "id_n": 11, "en_n": 5,
    },

    "Kelembagaan Desa Dinamis dan Budaya Adaptif": {
        "id": [
            ("Usulan pembaruan struktur pengurus banjar adat di {p} agar lebih aktif melayani warga", "rendah"),
            ("Mohon jadwal kegiatan adat di {p} dipublikasikan secara rutin di papan pengumuman desa", "rendah"),
            ("Balai budaya di {p} sudah lama tidak digunakan mohon dihidupkan kembali untuk kegiatan warga", "sedang"),
            ("Usulan pelatihan tari dan gamelan tradisional untuk generasi muda di {p}", "rendah"),
        ],
        "en": [
            ("Suggestion to add English information signs at the cultural sites {p}", "rendah"),
            ("The traditional cultural hall {p} seems unused and could host more community events", "sedang"),
            ("I would love to see a schedule of local ceremonies {p} published for visitors and residents", "rendah"),
        ],
        "id_n": 11, "en_n": 5,
    },
}


def gen_rows(templates, places, n):
    """Cycle templates and places to produce n unique (text, priority) rows."""
    rows = []
    for i in range(n):
        text, priority = templates[i % len(templates)]
        place = places[i % len(places)]
        rows.append((text.format(p=place), priority))
    return rows


def main():
    rows = []
    for category, spec in CATEGORY_DATA.items():
        pic = CATEGORY_PIC[category]

        id_rows = gen_rows(spec["id"], PLACES_ID, spec["id_n"])
        for text, priority in id_rows:
            rows.append([text, category, priority, pic])

        en_rows = gen_rows(spec["en"], PLACES_EN, spec["en_n"])
        for text, priority in en_rows:
            rows.append([text, category, priority, pic])

    assert len(rows) == 300, f"Expected 300 rows, got {len(rows)}"
    assert len(set(r[0] for r in rows)) == 300, "Duplicate text rows found"

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "category", "priority", "pic"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
