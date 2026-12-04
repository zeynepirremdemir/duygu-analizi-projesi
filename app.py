
import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------
# DUYGUPUSULASI - DUYGU ANALİZİ
# --------------------------------

st.set_page_config(
    page_title="DuyguPusulası",
    page_icon="🧭",
    layout="centered"
)

st.title("🧭 DuyguPusulası")
st.subheader("Yapay Zekâ ile Duygu Analizi")

st.write(
    "Türkçe bir cümle yazın. "
    "Yapay zekâ metninizdeki baskın duyguyu tahmin etsin."
)

# --------------------------------
# VERİ SETİ
# --------------------------------

veriler = {
    "metin": [
        "Bugün çok mutluyum",
        "Harika bir gün geçirdim",
        "İstediğim işi kazandım çok seviniyorum",
        "Seninle olmak beni mutlu ediyor",
        "Bugün kendimi çok iyi hissediyorum",
        "Hayalim sonunda gerçek oldu",
        "Bu haber beni çok sevindirdi",
        "Arkadaşlarımla çok eğlendim",
        "Hayatımın en güzel günü",
        "Her şey çok güzel",

        "Bugün çok üzgünüm",
        "Kendimi yalnız hissediyorum",
        "Onu çok özledim",
        "Bu ayrılık canımı acıtıyor",
        "Hiçbir şey yapmak istemiyorum",
        "Moralim çok bozuk",
        "Kalbim kırıldı",
        "Bugün ağlamak istiyorum",
        "Çok büyük bir hayal kırıklığı yaşadım",
        "İçimde büyük bir hüzün var",

        "Çok sinirlendim",
        "Bu yapılanlar kabul edilemez",
        "Artık sabrım kalmadı",
        "Bana böyle davranamazsın",
        "Bu haksızlığa çok kızgınım",
        "Yaptığın şey beni öfkelendirdi",
        "Bu kadar saygısızlık olmaz",
        "Artık yeter",
        "Çok öfkeliyim",
        "Beni gerçekten kızdırdın",

        "Çok korkuyorum",
        "Ya kötü bir şey olursa",
        "Karanlıkta yürümekten korkuyorum",
        "Kendimi güvende hissetmiyorum",
        "Bu sınavı geçememekten korkuyorum",
        "İçimde büyük bir endişe var",
        "Bir şey olacak diye korkuyorum",
        "Yalnız kalmaktan korkuyorum",
        "Çok tedirginim",
        "Başına bir şey gelmesinden korkuyorum",

        "Buna inanamıyorum",
        "Çok şaşırdım",
        "Bunu hiç beklemiyordum",
        "Nasıl yani",
        "Gözlerime inanamıyorum",
        "Bu gerçekten inanılmaz",
        "Beklenmedik bir sürpriz oldu",
        "Ne diyeceğimi bilemiyorum",
        "Bir anda karşıma çıktı",
        "Bu haber beni şoke etti",

        "Yarın okula gideceğim",
        "Saat üçte toplantı var",
        "Bugün marketten ekmek aldım",
        "Kitap masanın üzerinde",
        "Ders saat dokuzda başlayacak",
        "Otobüs durağı evimin karşısında",
        "Bilgisayarımı kapattım",
        "Bugün iki dersimiz var",
        "Dosyayı bilgisayara kaydettim",
        "Yarın hava durumuna bakacağım"
    ],

    "duygu": (
        ["mutluluk"] * 10 +
        ["üzüntü"] * 10 +
        ["öfke"] * 10 +
        ["korku"] * 10 +
        ["şaşkınlık"] * 10 +
        ["nötr"] * 10
    )
}

df = pd.DataFrame(veriler)

# --------------------------------
# MODEL EĞİTİMİ VE TEST
# --------------------------------

@st.cache_resource
def model_olustur():

    X_train, X_test, y_train, y_test = train_test_split(
        df["metin"],
        df["duygu"],
        test_size=0.25,
        random_state=42,
        stratify=df["duygu"]
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=3000
            )
        ),
        (
            "sinir_agi",
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                max_iter=500,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    test_tahmin = model.predict(X_test)
    dogruluk = accuracy_score(y_test, test_tahmin)

    # Son model bütün veri setiyle eğitilir.
    model.fit(df["metin"], df["duygu"])

    return model, dogruluk

model, dogruluk = model_olustur()

# --------------------------------
# KULLANICI ARAYÜZÜ
# --------------------------------

st.success("Yapay sinir ağı başarıyla eğitildi!")

st.write("### 📝 Metninizi yazın")

metin = st.text_area(
    "Analiz edilecek cümle:",
    placeholder="Örneğin: Bugün çok güzel bir haber aldım..."
)

if st.button("🔍 Duygumu Analiz Et"):

    if len(metin.strip()) < 3:
        st.warning("Lütfen bir cümle yazın.")

    else:
        tahmin = model.predict([metin])[0]
        olasiliklar = model.predict_proba([metin])[0]

        duygular = {
            "mutluluk": "😊 Mutluluk",
            "üzüntü": "😢 Üzüntü",
            "öfke": "😡 Öfke",
            "korku": "😨 Korku",
            "şaşkınlık": "😲 Şaşkınlık",
            "nötr": "😐 Nötr"
        }

        guven = max(olasiliklar) * 100

        st.markdown("---")
        st.subheader("Analiz Sonucu")

        st.write(
            "### " + duygular[tahmin]
        )

        st.metric(
            "Modelin güven skoru",
            f"%{guven:.2f}"
        )

        st.write("### Duygu olasılıkları")

        for duygu, oran in zip(
            model.classes_,
            olasiliklar
        ):
            st.progress(
                float(oran),
                text=duygular[duygu] +
                f" - %{oran * 100:.1f}"
            )

        st.caption(
            "Bu sonuç deneysel bir yapay zekâ tahminidir. "
            "Psikolojik tanı veya kesin duygu tespiti değildir."
        )

# --------------------------------
# MODEL PERFORMANSI
# --------------------------------

st.markdown("---")
st.subheader("📊 Model Performansı")

st.write(
    f"Test doğruluğu: %{dogruluk * 100:.2f}"
)

st.write("### Proje Bilgileri")
st.write("- Veri sayısı: 60 cümle")
st.write("- Duygu sınıfı: 6")
st.write("- Model: Çok Katmanlı Algılayıcı (MLP)")
st.write("- Özellik çıkarımı: TF-IDF")
st.write("- Aktivasyon fonksiyonu: ReLU")

st.markdown("---")
st.write("🧭 DuyguPusulası | Yapay Sinir Ağları Projesi")
