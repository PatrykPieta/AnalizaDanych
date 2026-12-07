# 🖥️ IT Salary Predictor — Frontend Dashboard (Vue 3)

Nowoczesny, interaktywny interfejs webowy (część **Osoby 4: Frontend Developer**) dla projektu **IT-Salary-Predictor** realizowanego w ramach przedmiotu **Analiza Danych (AGH)**.

Aplikacja komunikuje się w czasie rzeczywistym z backendem REST API (**FastAPI**) serwującym wytrenowany model uczenia maszynowego (**RandomForest**), umożliwiając wycenę profilu kandydata IT, analizę wpływu poszczególnych technologii na zarobki oraz podgląd globalnej ważności cech modelu.

---

## ✨ Główne funkcjonalności

- **Kalkulator Wynagrodzeń IT (Live ML)** — reaktywny formularz obsługujący wszystkie cechy wejściowe modelu regresji:
  - poziom doświadczenia (`Intern`, `Junior`, `Mid`, `Senior`, `Manager`, `C-Level`),
  - główna kategoria technologiczna (`Python`, `JavaScript / Frontend`, `Java`, `DevOps / Cloud`, `AI / ML`, `Data`, `.NET`, `Go` i inne ze słownika modelu),
  - tryb pracy (`Remote`, `Hybrid`, `Office`),
  - lokalizacja (`Warszawa`, `Kraków`, `Wrocław`, `Trójmiasto`, `Poznań`, `Aglomeracja Śląska`, `Łódź`, `Inne`),
  - forma rozliczenia (**B2B netto** / **UoP brutto**),
  - opcjonalny tytuł stanowiska (wykorzystywany przez cechy NLP modelu: `Lead`, `Architect`, `Cloud`, `AI`, `QA`).
- **Sekcja „Kluczowe Umiejętności”** — interaktywny wybór z 60 najpopularniejszych technologii rozpoznawanych przez model (`GET /api/metadata`) z możliwością dodawania własnych technologii oraz podglądem liczby dopasowanych skilli (`matched_skills`).
- **Panel „Estymowane widełki rynkowe”** — wyraźna prezentacja prognozowanego przedziału miesięcznego (`salary_range_low` – `salary_range_high`), estymacji punktowej (`predicted_salary_monthly`) oraz łącznego wpływu wybranego stacku technologicznego.
- **Interaktywna sekcja analityczna (`Chart.js`) z dwoma widokami**:
  1. **Wpływ wybranych umiejętności na wycenę ML** — wyliczany na żywo metodą *leave-one-out* przy użyciu wsadowego endpointu `POST /api/batch-predict` (porównanie wyceny profilu z daną umiejętnością vs bez niej).
  2. **Ważność cech modelu (Feature Importance)** — wizualizacja TOP 10 najważniejszych zmiennych modelu `RandomForest` pobieranych z `GET /api/metrics`.
- **Pasek metryk jakości modelu** — prezentacja na żywo `5-Fold CV R²`, `MAE (PLN)`, `MAPE (%)` oraz statusu połączenia z API (`API ML Online`).
- **Bezpieczny tryb Offline (Fallback)** — w przypadku braku uruchomionego backendu FastAPI aplikacja automatycznie przełącza się na lokalną estymację zapasową i wyświetla komunikat z możliwością ponowienia połączenia.

---

## 🛠️ Stos technologiczny

| Warstwa | Technologia |
| :--- | :--- |
| Framework UI | **Vue 3** (`<script setup>`, Composition API) |
| Bundler & Dev Server | **Vite 8** (z wbudowanym proxy `/api` → `http://localhost:8000`) |
| Stylowanie | **Tailwind CSS v4** (`@tailwindcss/vite`) — ciemny motyw analityczny |
| Wizualizacja danych | **Chart.js 4** + **vue-chartjs** |
| Jakość kodu | **ESLint 10**, **Oxlint**, **Prettier** |

---

## 📁 Struktura katalogu `frontend/`

```text
frontend/
├── index.html                 # Główny dokument HTML
├── package.json               # Zależności oraz skrypty npm (dev, build, lint, format)
├── vite.config.js             # Konfiguracja Vite, Tailwind CSS i proxy do FastAPI (:8000)
├── public/
│   └── favicon.ico
└── src/
    ├── main.js                # Punkt wejścia aplikacji Vue
    ├── style.css              # Konfiguracja Tailwind CSS
    ├── router/
    │   └── index.js           # Konfiguracja Vue Router
    ├── services/
    │   └── salaryApi.js       # Klient HTTP (fetch) do endpointów FastAPI ML
    └── App.vue                # Główny komponent dashboardu predykcyjnego i wykresów
```

---

## 🔌 Integracja z Backendem ML (FastAPI)

Domyślnie serwer deweloperski Vite przekierowuje żądania `/api/*` oraz `/health` na `http://localhost:8000` (konfiguracja w [`vite.config.js`](./vite.config.js)).

| Endpoint | Metoda | Zastosowanie we frontendzie |
| :--- | :---: | :--- |
| `/health` | `GET` | Sprawdzenie dostępności serwisu API |
| `/api/metadata` | `GET` | Pobranie kategorii, poziomów doświadczenia, miast i 60 popularnych umiejętności modelu |
| `/api/metrics` | `GET` | Pobranie metryk jakości (`CV R²`, `MAE`, `MAPE`) oraz `top_features` do wykresu ważności cech |
| `/api/predict` | `POST` | Prognoza stawki miesięcznej i estymowanych widełek rynkowych dla aktywnego profilu |
| `/api/batch-predict` | `POST` | Wyliczenie realnego wpływu (`Δ PLN`) poszczególnych wybranych umiejętności na wycenę |

### Zmienna środowiskowa (opcjonalnie)
Jeśli backend działa pod innym adresem niż `http://localhost:8000`, utwórz plik `frontend/.env.local`:
```env
VITE_API_BASE_URL=http://localhost:8000
```

---

## 🚀 Instrukcja uruchomienia

### Wymagania wstępne
- **Node.js** `>= 22.18` (lub `>= 24.12`) oraz `npm`
- Uruchomiony backend FastAPI na porcie `8000` (opcjonalnie — bez niego frontend uruchomi się w trybie offline)

### 1. Uruchomienie backendu ML (w głównym katalogu repozytorium)
```bash
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
```
*(lub przez Docker: `docker compose up -d api`)*

### 2. Instalacja zależności i start frontendu
```bash
cd frontend
npm install
npm run dev
```

Aplikacja będzie dostępna pod adresem: **http://localhost:5173/**

---

## 📦 Przydatne komendy npm

```bash
# Uruchomienie serwera deweloperskiego z Hot Module Replacement
npm run dev

# Budowanie wersji produkcyjnej (katalog dist/)
npm run build

# Lokalny podgląd zbudowanej wersji produkcyjnej
npm run preview

# Sprawdzenie i automatyczna naprawa błędów (Oxlint + ESLint)
npm run lint

# Formatowanie kodu (Prettier)
npm run format
```
