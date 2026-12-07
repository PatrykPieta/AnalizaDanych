<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Bar } from 'vue-chartjs'
import {
  Chart as ChartJS,
  Title,
  Tooltip,
  Legend,
  BarElement,
  CategoryScale,
  LinearScale,
} from 'chart.js'
import {
  batchPredictSalaries,
  fetchMarketStats,
  fetchMetadata,
  fetchMetrics,
  predictSalary,
} from '@/services/salaryApi'

ChartJS.register(Title, Tooltip, Legend, BarElement, CategoryScale, LinearScale)

// Domyślne metadane (zgodne ze schematem modelu RandomForest, nadpisywane przez GET /api/metadata)
const DEFAULT_CATEGORIES = [
  'python',
  'javascript',
  'java',
  'net',
  'devops',
  'data',
  'ai',
  'go',
  'c',
  'mobile',
  'testing',
  'security',
  'analytics',
  'architecture',
  'ux',
  'pm',
  'admin',
  'php',
  'ruby',
  'scala',
  'erp',
  'game',
  'support',
  'html',
  'other',
]

const MAX_SKILLS = 10
const DEFAULT_SENIORITIES = ['intern', 'junior', 'mid', 'senior', 'manager', 'c_level']
const DEFAULT_WORKPLACES = ['remote', 'hybrid', 'office']
const DEFAULT_CITIES = [
  'Warszawa',
  'Kraków',
  'Wrocław',
  'Trójmiasto (Gdańsk/Gdynia/Sopot)',
  'Poznań',
  'Aglomeracja Śląska (Katowice)',
  'Łódź',
  'Inne',
]

const DEFAULT_POPULAR_SKILLS = [
  'Python',
  'SQL',
  'Docker',
  'AWS',
  'Kubernetes',
  'TypeScript',
  'JavaScript',
  'React',
  'Vue',
  'Node.js',
  'Java',
  'C#',
  'PostgreSQL',
  'Azure',
  'GCP',
  'CI/CD',
  'Linux',
  'Git',
  'Terraform',
  'Kafka',
]

const CATEGORY_LABELS = {
  python: 'Python',
  javascript: 'JavaScript / Frontend',
  java: 'Java',
  net: '.NET / C#',
  devops: 'DevOps / Cloud',
  data: 'Data Engineering / BI',
  ai: 'AI / Machine Learning',
  go: 'Go (Golang)',
  c: 'C / C++',
  mobile: 'Mobile (iOS / Android)',
  testing: 'QA / Testing',
  security: 'Cybersecurity',
  analytics: 'Analytics',
  architecture: 'Architecture',
  ux: 'UX / UI Design',
  pm: 'Product / Project Mgmt',
  admin: 'Admin / Infrastructure',
  php: 'PHP',
  ruby: 'Ruby',
  scala: 'Scala',
  erp: 'ERP / SAP',
  game: 'GameDev',
  support: 'IT Support',
  html: 'HTML / CSS',
  other: 'Inne IT',
}

const SENIORITY_LABELS = {
  intern: 'Intern / Stażysta',
  junior: 'Junior',
  mid: 'Mid / Regular',
  senior: 'Senior',
  manager: 'Manager / Lead',
  c_level: 'C-Level / Executive',
}

const WORKPLACE_LABELS = {
  remote: 'Remote (Zdalnie)',
  hybrid: 'Hybrid (Hybrydowo)',
  office: 'Office (Stacjonarnie)',
}

const FEATURE_LABELS = {
  seniority_ordinal: 'Poziom doświadczenia',
  skills_count: 'Liczba umiejętności',
  title_has_qa_tester: 'Tytuł: QA / Tester',
  title_has_lead_principal_architect: 'Tytuł: Lead / Architect',
  contract_uop: 'Umowa o Pracę (UoP)',
  contract_b2b: 'Kontrakt B2B',
  cat_support: 'Kategoria: Support',
  city_warszawa: 'Miasto: Warszawa',
  cat_game: 'Kategoria: GameDev',
  cat_testing: 'Kategoria: Testing',
  cat_analytics: 'Kategoria: Analytics',
  workplace_office: 'Tryb: Office',
  workplace_hybrid: 'Tryb: Hybrid',
  cat_ux: 'Kategoria: UX/UI',
  cat_admin: 'Kategoria: Admin',
  title_has_data_ai: 'Tytuł: Data / AI',
  title_has_devops_cloud: 'Tytuł: DevOps / Cloud',
  city_inne: 'Miasto: Inne',
}

// Listy opcji (dynamicznie zasilane z API)
const categories = ref([...DEFAULT_CATEGORIES])
const seniorities = ref([...DEFAULT_SENIORITIES])
const workplaceTypes = ref([...DEFAULT_WORKPLACES])
const cities = ref([...DEFAULT_CITIES])
const availableSkills = ref([...DEFAULT_POPULAR_SKILLS])

// Stan formularza
const selectedExperience = ref('mid')
const selectedCategory = ref('python')
const selectedWorkMode = ref('remote')
const selectedLocation = ref('Warszawa')
const selectedContract = ref('b2b')
const jobTitle = ref('')
const selectedSkills = ref(['Python', 'Docker', 'AWS', 'SQL'])
const customSkillInput = ref('')
const showAllSkills = ref(false)
const isSkillLimitReached = computed(() => selectedSkills.value.length >= MAX_SKILLS)

// Stan połączenia z backendem ML (FastAPI)
const apiOnline = ref(false)
const isLoading = ref(false)
const apiError = ref('')
const activeChartTab = ref('skills') // 'skills' | 'importance'

// Wynik predykcji z API (lub fallback lokalny)
const prediction = ref({
  predicted_salary_monthly: 19200,
  salary_range_low: 15300,
  salary_range_high: 23100,
  currency: 'PLN',
  contract_type: 'B2B',
  matched_skills: ['Python', 'Docker', 'AWS', 'SQL'],
  model_used: 'RandomForest',
})

// Wpływ poszczególnych umiejętności (z /api/batch-predict lub fallback)
const skillImpacts = ref([
  { label: 'Python', value: 1400 },
  { label: 'Docker', value: 800 },
  { label: 'AWS', value: 1200 },
  { label: 'SQL', value: 600 },
])
const stackTotalImpact = ref(4000)

// Metryki wytrenowanego modelu z /api/metrics (fallback zgodny z models/metrics.json)
const modelMetrics = ref({
  best_model: 'RandomForest',
  test_metrics: {
    r2_score: 0.4299,
    rmse_pln: 5601.86,
    mae_pln: 3890.12,
    median_ae_pln: 2890.96,
    mape_pct: 18.01,
  },
  cv_r2_5fold: {
    mean: 0.5584,
    std: 0.0289,
  },
  top_features: {
    seniority_ordinal: 0.51377,
    skills_count: 0.05593,
    title_has_qa_tester: 0.02712,
    title_has_lead_principal_architect: 0.02708,
    contract_uop: 0.02322,
    cat_support: 0.02055,
    city_warszawa: 0.01804,
    contract_b2b: 0.01744,
    cat_game: 0.01632,
    cat_testing: 0.01587,
  },
})

// Statystyki rynku IT z bazy danych SQL (GET /api/market-stats)
const marketStats = ref({
  db_engine: 'SQLite',
  total_offers: 10233,
  offers_with_salary: 4198,
  offers_valid_range: 4109,
  hidden_salary_pct: 59.0,
  by_seniority: {
    intern: { count: 6, median: 6950, mean: 6319 },
    junior: { count: 144, median: 9000, mean: 9633 },
    mid: { count: 1471, median: 19320, mean: 19236 },
    senior: { count: 2305, median: 24780, mean: 24916 },
    manager: { count: 160, median: 26040, mean: 26918 },
    c_level: { count: 23, median: 35000, mean: 36338 },
  },
  by_contract: {
    b2b: { count: 3538, median: 23100, mean: 23090 },
    uop: { count: 571, median: 19000, mean: 20599 },
  },
  by_workplace: {
    remote: { count: 1917, median: 23520, mean: 23539 },
    hybrid: { count: 2063, median: 22400, mean: 22360 },
    office: { count: 129, median: 15600, mean: 17492 },
  },
})

const formatCategoryLabel = (key) =>
  CATEGORY_LABELS[key] || key.charAt(0).toUpperCase() + key.slice(1)

const formatSeniorityLabel = (key) =>
  SENIORITY_LABELS[key] || key.charAt(0).toUpperCase() + key.slice(1)

const formatWorkplaceLabel = (key) =>
  WORKPLACE_LABELS[key] || key.charAt(0).toUpperCase() + key.slice(1)

const formatFeatureName = (key) => {
  if (FEATURE_LABELS[key]) return FEATURE_LABELS[key]
  if (key.startsWith('cat_')) return `Kategoria: ${formatCategoryLabel(key.slice(4))}`
  if (key.startsWith('skill_')) return `Skill: ${key.slice(6)}`
  if (key.startsWith('city_')) return `Miasto: ${key.slice(5)}`
  return key
}

const visibleSkills = computed(() => {
  if (showAllSkills.value) return availableSkills.value
  const topSlice = availableSkills.value.slice(0, 18)
  const extraSelected = selectedSkills.value.filter((s) => !topSlice.includes(s))
  return [...topSlice, ...extraSelected]
})

const quickStats = computed(() => {
  const cvR2 = modelMetrics.value?.cv_r2_5fold?.mean ?? 0.5584
  const mae = Math.round(modelMetrics.value?.test_metrics?.mae_pln ?? 3890)
  const mape = (modelMetrics.value?.test_metrics?.mape_pct ?? 18.0).toFixed(1)
  const modelName = modelMetrics.value?.best_model || prediction.value.model_used || 'RandomForest'

  return [
    {
      label: 'Aktywny model ML',
      value: modelName,
      trend: `5-Fold CV R²: ${cvR2.toFixed(3)}`,
    },
    {
      label: 'Średni błąd estymacji (MAE)',
      value: `${mae.toLocaleString('pl-PL')} PLN`,
      trend: `MAPE: ${mape}%`,
    },
    {
      label: 'Zbiór treningowy JustJoin.it',
      value: '10 200+ ofert',
      trend: apiOnline.value ? 'FastAPI połączone' : 'Tryb offline',
    },
  ]
})

const toggleSkill = (skillName) => {
  const index = selectedSkills.value.indexOf(skillName)
  if (index > -1) {
    selectedSkills.value.splice(index, 1)
  } else {
    if (isSkillLimitReached.value) return
    selectedSkills.value.push(skillName)
  }
}

const addCustomSkill = () => {
  if (isSkillLimitReached.value) return
  const trimmed = customSkillInput.value.trim()
  if (!trimmed) return

  const existing = availableSkills.value.find(
    (s) => s.toLowerCase() === trimmed.toLowerCase(),
  )

  if (existing) {
    if (!selectedSkills.value.includes(existing)) {
      selectedSkills.value.push(existing)
    }
  } else {
    availableSkills.value.unshift(trimmed)
    selectedSkills.value.push(trimmed)
  }

  customSkillInput.value = ''
}

// Lokalny fallback, jeśli backend FastAPI (port 8000) jest aktualnie wyłączony
const computeLocalFallback = () => {
  const baseMap = {
    intern: 5500,
    junior: 9500,
    mid: 16500,
    senior: 24500,
    manager: 28000,
    c_level: 34000,
  }
  const catBoost = {
    ai: 2200,
    architecture: 2500,
    devops: 1800,
    security: 1800,
    go: 1900,
    python: 1300,
    data: 1400,
    java: 1400,
    javascript: 1100,
    net: 1200,
    testing: -1200,
    support: -2800,
  }
  const cityBoost = {
    Warszawa: 1200,
    Kraków: 700,
    Wrocław: 600,
    'Trójmiasto (Gdańsk/Gdynia/Sopot)': 500,
  }
  const contractMult = selectedContract.value === 'uop' ? 0.86 : 1.0
  const workMod =
    selectedWorkMode.value === 'remote' ? 600 : selectedWorkMode.value === 'hybrid' ? 200 : -400

  const skillsBonusList = selectedSkills.value.map((skill, idx) => {
    const knownBonus = {
      AWS: 1200,
      Kubernetes: 1300,
      Python: 1000,
      Docker: 800,
      Terraform: 1100,
      Kafka: 1000,
      TypeScript: 800,
      SQL: 600,
      PostgreSQL: 700,
      Azure: 1000,
      GCP: 1000,
      'CI/CD': 700,
    }
    return {
      label: skill,
      value: knownBonus[skill] ?? 600 + (idx % 3) * 150,
    }
  })

  const totalSkills = skillsBonusList.reduce((acc, s) => acc + s.value, 0)
  const rawBase =
    (baseMap[selectedExperience.value] ?? 16500) +
    (catBoost[selectedCategory.value] ?? 800) +
    (cityBoost[selectedLocation.value] ?? 200) +
    workMod

  const predicted = Math.round((rawBase + totalSkills) * contractMult / 100) * 100
  const margin = Math.min(3900, Math.max(800, Math.round((predicted * 0.14) / 100) * 100))

  prediction.value = {
    predicted_salary_monthly: predicted,
    salary_range_low: Math.max(3500, predicted - margin),
    salary_range_high: predicted + margin,
    currency: 'PLN',
    contract_type: selectedContract.value.toUpperCase(),
    matched_skills: [...selectedSkills.value],
    model_used: 'Estymacja lokalna (API offline)',
  }
  skillImpacts.value = skillsBonusList
  stackTotalImpact.value = totalSkills
}

let requestCounter = 0
let debounceTimer = null

const runPrediction = async () => {
  const currentReq = ++requestCounter
  isLoading.value = true
  apiError.value = ''

  const payload = {
    category: selectedCategory.value,
    seniority: selectedExperience.value,
    workplace_type: selectedWorkMode.value,
    city: selectedLocation.value,
    is_remote: selectedWorkMode.value === 'remote',
    primary_contract_type: selectedContract.value,
    skills: [...selectedSkills.value],
    title: jobTitle.value.trim(),
  }

  try {
    const predRes = await predictSalary(payload)
    if (currentReq !== requestCounter) return

    prediction.value = predRes
    apiOnline.value = true

    // Obliczanie realnego wpływu poszczególnych umiejętności za pomocą /api/batch-predict
    if (selectedSkills.value.length > 0) {
      const offers = [
        // 0: profil bazowy bez dodatkowych umiejętności
        { ...payload, skills: [] },
        // 1..N: profil z usuniętą jedną umiejętnością (leave-one-out marginal impact)
        ...selectedSkills.value.map((skill) => ({
          ...payload,
          skills: selectedSkills.value.filter((s) => s !== skill),
        })),
      ]

      const batchRes = await batchPredictSalaries(offers)
      if (currentReq !== requestCounter) return

      const preds = batchRes.predictions || []
      const baseSalary = preds[0]?.predicted_salary_monthly ?? predRes.predicted_salary_monthly
      const fullSalary = predRes.predicted_salary_monthly

      stackTotalImpact.value = Math.round(fullSalary - baseSalary)
      skillImpacts.value = selectedSkills.value.map((skill, idx) => {
        const withoutSkill = preds[idx + 1]?.predicted_salary_monthly ?? fullSalary
        return {
          label: skill,
          value: Math.round(fullSalary - withoutSkill),
        }
      })
    } else {
      stackTotalImpact.value = 0
      skillImpacts.value = []
    }
  } catch {
    if (currentReq !== requestCounter) return
    apiOnline.value = false
    apiError.value =
      'Backend FastAPI (http://localhost:8000) jest niedostępny — wyświetlam lokalną estymację zapasową.'
    computeLocalFallback()
  } finally {
    if (currentReq === requestCounter) {
      isLoading.value = false
    }
  }
}

const schedulePrediction = () => {
  clearTimeout(debounceTimer)
  debounceTimer = setTimeout(() => {
    runPrediction()
  }, 220)
}

const loadInitialData = async () => {
  try {
    const [meta, metrics, market] = await Promise.all([
      fetchMetadata(),
      fetchMetrics(),
      fetchMarketStats().catch(() => null),
    ])
    apiOnline.value = true

    if (Array.isArray(meta.categories) && meta.categories.length) {
      categories.value = meta.categories
      if (!categories.value.includes(selectedCategory.value)) {
        selectedCategory.value = categories.value[0]
      }
    }
    if (Array.isArray(meta.seniorities) && meta.seniorities.length) {
      seniorities.value = meta.seniorities
    }
    if (Array.isArray(meta.workplace_types) && meta.workplace_types.length) {
      workplaceTypes.value = meta.workplace_types
    }
    if (Array.isArray(meta.cities) && meta.cities.length) {
      cities.value = meta.cities
    }
    if (Array.isArray(meta.popular_skills) && meta.popular_skills.length) {
      availableSkills.value = meta.popular_skills
    }
    if (metrics) {
      modelMetrics.value = metrics
    }
    if (market) {
      marketStats.value = market
    }
  } catch {
    apiOnline.value = false
  }

  await runPrediction()
}

onMounted(() => {
  loadInitialData()
})

onBeforeUnmount(() => {
  clearTimeout(debounceTimer)
})

watch(
  [
    selectedExperience,
    selectedCategory,
    selectedWorkMode,
    selectedLocation,
    selectedContract,
    jobTitle,
    selectedSkills,
  ],
  () => {
    schedulePrediction()
  },
  { deep: true },
)

// Wykres 1: Wpływ poszczególnych umiejętności (delta PLN z modelu ML)
const skillsChartData = computed(() => {
  const items = [
    {
      label: 'Łączny stack',
      value: stackTotalImpact.value,
      isTotal: true,
    },
    ...skillImpacts.value.map((s) => ({
      label: s.label,
      value: s.value,
      isTotal: false,
    })),
  ]

  return {
    labels: items.map((i) => i.label),
    datasets: [
      {
        label: 'Wpływ na estymację (PLN)',
        data: items.map((i) => i.value),
        backgroundColor: items.map((i) => {
          if (i.isTotal) return 'rgba(139, 92, 246, 0.8)' // violet-500
          if (i.value < 0) return 'rgba(244, 63, 94, 0.7)' // rose-500
          return 'rgba(16, 185, 129, 0.78)' // emerald-500
        }),
        borderColor: items.map((i) => {
          if (i.isTotal) return '#a78bfa'
          if (i.value < 0) return '#fb7185'
          return '#34d399'
        }),
        borderWidth: 2,
        borderRadius: 8,
        maxBarThickness: 56,
      },
    ],
  }
})

// Wykres 2: Ważność cech wytrenowanego modelu (Feature Importance z /api/metrics)
const importanceChartData = computed(() => {
  const entries = Object.entries(modelMetrics.value?.top_features || {}).slice(0, 10)
  return {
    labels: entries.map(([k]) => formatFeatureName(k)),
    datasets: [
      {
        label: 'Ważność cechy (%)',
        data: entries.map(([, v]) => Number((v * 100).toFixed(2))),
        backgroundColor: entries.map((_, idx) =>
          idx === 0 ? 'rgba(16, 185, 129, 0.82)' : 'rgba(99, 102, 241, 0.75)',
        ),
        borderColor: entries.map((_, idx) => (idx === 0 ? '#34d399' : '#818cf8')),
        borderWidth: 2,
        borderRadius: 8,
        maxBarThickness: 48,
      },
    ],
  }
})

// Wykres 3: Mediana zarobków wg poziomu doświadczenia z bazy SQL (GET /api/market-stats)
const marketChartData = computed(() => {
  const bySen = marketStats.value?.by_seniority || {}
  const order = ['intern', 'junior', 'mid', 'senior', 'manager', 'c_level'].filter((k) => bySen[k])
  return {
    labels: order.map((k) => formatSeniorityLabel(k)),
    datasets: [
      {
        label: 'Mediana zarobków (PLN)',
        data: order.map((k) => Number(bySen[k]?.median || 0)),
        counts: order.map((k) => Number(bySen[k]?.count || 0)),
        backgroundColor: order.map((k) =>
          k === 'intern' || k === 'c_level'
            ? 'rgba(245, 158, 11, 0.75)'
            : 'rgba(56, 189, 248, 0.78)',
        ),
        borderColor: order.map((k) =>
          k === 'intern' || k === 'c_level' ? '#fbbf24' : '#38bdf8',
        ),
        borderWidth: 2,
        borderRadius: 8,
        maxBarThickness: 52,
      },
    ],
  }
})

const activeChartData = computed(() => {
  if (activeChartTab.value === 'skills') return skillsChartData.value
  if (activeChartTab.value === 'market') return marketChartData.value
  return importanceChartData.value
})

const activeChartOptions = computed(() => {
  const tab = activeChartTab.value
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 300 },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: 'rgba(15, 23, 42, 0.96)',
        titleColor: '#f8fafc',
        bodyColor: '#cbd5e1',
        borderColor: 'rgba(139, 92, 246, 0.45)',
        borderWidth: 1,
        padding: 12,
        cornerRadius: 10,
        callbacks: {
          label: (context) => {
            const raw = Number(context.raw || 0)
            if (tab === 'skills') {
              const sign = raw > 0 ? '+' : ''
              return ` ${sign}${raw.toLocaleString('pl-PL')} PLN względem braku tej cechy`
            }
            if (tab === 'market') {
              const cnt = context.dataset?.counts?.[context.dataIndex] ?? 0
              return ` Mediana: ${raw.toLocaleString('pl-PL')} PLN (${cnt} ofert w bazie SQL)`
            }
            return ` ${raw.toFixed(2)}% wagi w modelu RandomForest`
          },
        },
      },
    },
    scales: {
      x: {
        grid: { display: false },
        ticks: {
          color: '#cbd5e1',
          font: { size: 11, weight: '600' },
        },
        border: { color: 'rgba(51, 65, 85, 0.6)' },
      },
      y: {
        beginAtZero: true,
        grid: { color: 'rgba(51, 65, 85, 0.35)' },
        ticks: {
          color: '#94a3b8',
          font: { size: 11 },
          callback: (value) => {
            const num = Number(value)
            if (tab === 'skills') {
              return `${num > 0 ? '+' : ''}${num.toLocaleString('pl-PL')} PLN`
            }
            if (tab === 'market') {
              return `${num.toLocaleString('pl-PL')} PLN`
            }
            return `${num}%`
          },
        },
        border: { display: false },
      },
    },
  }
})
</script>

<template>
  <div class="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-indigo-500 selection:text-white">
    <!-- Nowoczesny, ciemny nagłówek -->
    <header class="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-900/85 backdrop-blur-md">
      <div class="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 h-18 flex items-center justify-between">
        <!-- Logo & Brand -->
        <div class="flex items-center gap-3.5">
          <div
            class="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 via-violet-500 to-emerald-400 p-0.5 shadow-lg shadow-indigo-500/20"
          >
            <div class="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
              <svg
                class="w-5 h-5 text-indigo-400"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                stroke-width="2"
              >
                <path
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"
                />
              </svg>
            </div>
          </div>

          <div>
            <div class="flex items-center gap-2.5">
              <span class="text-lg sm:text-xl font-bold tracking-tight bg-gradient-to-r from-white via-slate-100 to-indigo-300 bg-clip-text text-transparent">
                IT Salary Predictor
              </span>
              <span class="hidden sm:inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-semibold bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
                ML Powered
              </span>
            </div>
            <p class="text-xs text-slate-400 hidden sm:block">
              Kalkulator wynagrodzeń zintegrowany z modelem RandomForest (JustJoin.it AGH)
            </p>
          </div>
        </div>

        <!-- Prawa strona nagłówka: status połączenia z API ML -->
        <div class="flex items-center gap-3">
          <div
            class="flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors"
            :class="
              apiOnline
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
            "
          >
            <span
              class="w-2 h-2 rounded-full"
              :class="apiOnline ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'"
            ></span>
            <span>{{ apiOnline ? `API ML Online (${prediction.model_used})` : 'Tryb offline (zapasowy)' }}</span>
          </div>

          <a
            href="http://localhost:8000/docs"
            target="_blank"
            rel="noopener noreferrer"
            class="hidden sm:inline-flex px-3.5 py-2 rounded-lg text-xs font-medium bg-indigo-600/20 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-600/30 transition-colors"
          >
            Swagger API
          </a>
        </div>
      </div>
    </header>

    <!-- Główna zawartość dashboardu -->
    <main class="flex-1 relative py-8 sm:py-12 px-4 sm:px-6 lg:px-8">
      <!-- Dekoracyjna poświata w tle -->
      <div
        class="pointer-events-none absolute inset-x-0 top-0 -z-10 overflow-hidden flex justify-center"
        aria-hidden="true"
      >
        <div class="w-[42rem] h-[20rem] bg-indigo-600/15 blur-[120px] rounded-full"></div>
      </div>

      <div class="max-w-5xl mx-auto space-y-8">
        <!-- Pasek metryk modelu ML -->
        <section aria-label="Metryki modelu ML" class="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div
            v-for="stat in quickStats"
            :key="stat.label"
            class="rounded-xl bg-slate-900/70 border border-slate-800/80 p-4 flex flex-col justify-between"
          >
            <span class="text-xs text-slate-400 font-medium">{{ stat.label }}</span>
            <div class="mt-2 flex items-baseline justify-between gap-2">
              <span class="text-xl font-bold text-white tracking-tight">{{ stat.value }}</span>
              <span class="text-xs font-medium text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded-md border border-emerald-500/20">
                {{ stat.trend }}
              </span>
            </div>
          </div>
        </section>

        <!-- Komunikat trybu offline (jeśli FastAPI nie działa) -->
        <div
          v-if="apiError"
          class="rounded-xl bg-amber-500/10 border border-amber-500/30 px-4 py-3 text-xs text-amber-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
        >
          <span>{{ apiError }}</span>
          <button
            type="button"
            class="self-start sm:self-center px-3 py-1 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-100 font-semibold cursor-pointer"
            @click="loadInitialData"
          >
            Ponów połączenie
          </button>
        </div>

        <!-- Centralna karta kalkulatora wynagrodzeń -->
        <section
          aria-labelledby="calculator-card-title"
          class="rounded-2xl bg-slate-900/90 border border-slate-800 shadow-2xl shadow-black/50 overflow-hidden"
        >
          <!-- Górny pasek akcentujący karty -->
          <div class="h-1.5 w-full bg-gradient-to-r from-indigo-500 via-violet-500 to-emerald-400"></div>

          <div class="p-6 sm:p-10">
            <!-- Nagłówek karty -->
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-slate-800">
              <div>
                <span class="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-400">
                  Moduł predykcyjny ML
                </span>
                <h1 id="calculator-card-title" class="mt-1 text-2xl sm:text-3xl font-bold text-white tracking-tight">
                  Kalkulator Wynagrodzeń IT
                </h1>
                <p class="mt-1 text-sm text-slate-400">
                  Wypełnij profil stanowiska — aplikacja odpytuje wytrenowany model regresji
                  <span class="text-slate-200 font-medium">FastAPI /api/predict</span> w czasie rzeczywistym.
                </p>
              </div>

              <!-- Przełącznik umowy B2B / UoP -->
              <div class="inline-flex rounded-xl bg-slate-950 p-1 border border-slate-800 self-start sm:self-center">
                <button
                  type="button"
                  class="px-4 py-2 rounded-lg text-xs font-semibold transition-all cursor-pointer"
                  :class="
                    selectedContract === 'b2b'
                      ? 'bg-indigo-600 text-white shadow-md shadow-indigo-900/50'
                      : 'text-slate-400 hover:text-slate-200'
                  "
                  @click="selectedContract = 'b2b'"
                >
                  B2B (netto)
                </button>
                <button
                  type="button"
                  class="px-4 py-2 rounded-lg text-xs font-semibold transition-all cursor-pointer"
                  :class="
                    selectedContract === 'uop'
                      ? 'bg-violet-600 text-white shadow-md shadow-violet-900/50'
                      : 'text-slate-400 hover:text-slate-200'
                  "
                  @click="selectedContract = 'uop'"
                >
                  UoP (brutto)
                </button>
              </div>
            </div>

            <!-- Interaktywny formularz kalkulatora -->
            <form class="mt-8 space-y-7" @submit.prevent>
              <!-- 4 główne dropdowny: Poziom doświadczenia, Kategoria/Technologia, Tryb pracy, Lokalizacja -->
              <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
                <!-- 1. Dropdown: Poziom doświadczenia -->
                <div class="space-y-2">
                  <label
                    for="experience-select"
                    class="block text-xs font-semibold uppercase tracking-wider text-slate-300"
                  >
                    Poziom doświadczenia
                  </label>
                  <div class="relative">
                    <select
                      id="experience-select"
                      v-model="selectedExperience"
                      class="w-full appearance-none rounded-xl bg-slate-950/90 border border-slate-700/80 px-4 py-3 pr-10 text-sm font-medium text-slate-100 shadow-inner transition focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 hover:border-slate-600 cursor-pointer"
                    >
                      <option
                        v-for="level in seniorities"
                        :key="level"
                        :value="level"
                        class="bg-slate-900 text-slate-100"
                      >
                        {{ formatSeniorityLabel(level) }}
                      </option>
                    </select>
                    <div class="pointer-events-none absolute inset-y-0 right-0 flex items-center px-3.5 text-slate-400">
                      <svg class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                        <path stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7" />
                      </svg>
                    </div>
                  </div>
                </div>

                <!-- 2. Dropdown: Kategoria / Główna technologia -->
                <div class="space-y-2">
                  <label
                    for="category-select"
                    class="block text-xs font-semibold uppercase tracking-wider text-slate-300"
                  >
                    Główna technologia
                  </label>
                  <div class="relative">
                    <select
                      id="category-select"
                      v-model="selectedCategory"
                      class="w-full appearance-none rounded-xl bg-slate-950/90 border border-slate-700/80 px-4 py-3 pr-10 text-sm font-medium text-slate-100 shadow-inner transition focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 hover:border-slate-600 cursor-pointer"
                    >
                      <option
                        v-for="cat in categories"
                        :key="cat"
                        :value="cat"
                        class="bg-slate-900 text-slate-100"
                      >
                        {{ formatCategoryLabel(cat) }}
                      </option>
                    </select>
                    <div class="pointer-events-none absolute inset-y-0 right-0 flex items-center px-3.5 text-slate-400">
                      <svg class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                        <path stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7" />
                      </svg>
                    </div>
                  </div>
                </div>

                <!-- 3. Dropdown: Tryb pracy -->
                <div class="space-y-2">
                  <label
                    for="workmode-select"
                    class="block text-xs font-semibold uppercase tracking-wider text-slate-300"
                  >
                    Tryb pracy
                  </label>
                  <div class="relative">
                    <select
                      id="workmode-select"
                      v-model="selectedWorkMode"
                      class="w-full appearance-none rounded-xl bg-slate-950/90 border border-slate-700/80 px-4 py-3 pr-10 text-sm font-medium text-slate-100 shadow-inner transition focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 hover:border-slate-600 cursor-pointer"
                    >
                      <option
                        v-for="mode in workplaceTypes"
                        :key="mode"
                        :value="mode"
                        class="bg-slate-900 text-slate-100"
                      >
                        {{ formatWorkplaceLabel(mode) }}
                      </option>
                    </select>
                    <div class="pointer-events-none absolute inset-y-0 right-0 flex items-center px-3.5 text-slate-400">
                      <svg class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                        <path stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7" />
                      </svg>
                    </div>
                  </div>
                </div>

                <!-- 4. Dropdown: Lokalizacja -->
                <div class="space-y-2">
                  <label
                    for="location-select"
                    class="block text-xs font-semibold uppercase tracking-wider text-slate-300"
                  >
                    Lokalizacja
                  </label>
                  <div class="relative">
                    <select
                      id="location-select"
                      v-model="selectedLocation"
                      class="w-full appearance-none rounded-xl bg-slate-950/90 border border-slate-700/80 px-4 py-3 pr-10 text-sm font-medium text-slate-100 shadow-inner transition focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 hover:border-slate-600 cursor-pointer"
                    >
                      <option
                        v-for="city in cities"
                        :key="city"
                        :value="city"
                        class="bg-slate-900 text-slate-100"
                      >
                        {{ city }}
                      </option>
                    </select>
                    <div class="pointer-events-none absolute inset-y-0 right-0 flex items-center px-3.5 text-slate-400">
                      <svg class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                        <path stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7" />
                      </svg>
                    </div>
                  </div>
                </div>
              </div>

              <!-- Opcjonalny tytuł stanowiska (uwzględniany przez cechy NLP modelu ML) -->
              <div class="space-y-2">
                <label
                  for="job-title-input"
                  class="block text-xs font-semibold uppercase tracking-wider text-slate-300"
                >
                  Tytuł stanowiska <span class="text-slate-500 normal-case font-normal">(opcjonalnie — model analizuje słowa kluczowe jak Lead, Architect, Cloud, AI, QA)</span>
                </label>
                <input
                  id="job-title-input"
                  v-model="jobTitle"
                  type="text"
                  placeholder="np. Senior Python Backend Developer, Lead Cloud Architect, Fullstack Vue Engineer..."
                  class="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 px-4 py-3 text-sm font-medium text-white placeholder-slate-500 shadow-inner transition focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 hover:border-slate-600"
                />
              </div>

              <!-- Sekcja: Kluczowe Umiejętności -->
              <div class="rounded-xl bg-slate-950/80 border border-slate-800/90 p-5 sm:p-6 space-y-5">
                <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <div class="flex flex-wrap items-center gap-2">
                      <h2 class="text-sm font-bold uppercase tracking-wider text-white">
                        Kluczowe Umiejętności
                      </h2>
                      <span
                        class="px-2 py-0.5 rounded-full text-[11px] font-semibold border"
                        :class="
                          isSkillLimitReached
                            ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                            : 'bg-slate-800/90 text-slate-300 border-slate-700'
                        "
                      >
                        {{ selectedSkills.length }} / {{ MAX_SKILLS }}
                      </span>
                      <span
                        class="px-2 py-0.5 rounded-full text-[11px] font-semibold border"
                        :class="
                          stackTotalImpact >= 0
                            ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                            : 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                        "
                      >
                        {{ stackTotalImpact >= 0 ? '+' : '' }}{{ stackTotalImpact.toLocaleString('pl-PL') }} PLN wpływ stacku
                      </span>
                    </div>
                    <p class="mt-1 text-xs text-slate-400">
                      Lista zasilana słownikiem top {{ availableSkills.length }} technologii z modelu ML. Możesz też wpisać własne.
                    </p>
                    <p
                      v-if="isSkillLimitReached"
                      class="mt-1.5 text-xs font-medium text-amber-300"
                    >
                      Osiągnięto limit 10 umiejętności (maksimum w danych treningowych JustJoin.it). Odznacz jedną, aby dodać kolejną.
                    </p>
                  </div>

                  <!-- Pole do wpisania własnej technologii -->
                  <div class="flex items-center gap-2 w-full sm:w-auto">
                    <input
                      v-model="customSkillInput"
                      type="text"
                      :disabled="isSkillLimitReached"
                      placeholder="Dodaj np. FastAPI, Rust..."
                      class="w-full sm:w-52 rounded-xl bg-slate-900 border border-slate-700/80 px-3.5 py-2 text-xs font-medium text-white placeholder-slate-500 focus:border-violet-500 focus:outline-none focus:ring-2 focus:ring-violet-500/30 disabled:opacity-40 disabled:cursor-not-allowed"
                      @keydown.enter.prevent="addCustomSkill"
                    />
                    <button
                      type="button"
                      :disabled="isSkillLimitReached"
                      class="shrink-0 px-3.5 py-2 rounded-xl text-xs font-semibold bg-violet-600/25 text-violet-200 border border-violet-500/40 hover:bg-violet-600/40 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                      @click="addCustomSkill"
                    >
                      + Dodaj
                    </button>
                  </div>
                </div>

                <!-- Kafelki technologii -->
                <div class="flex flex-wrap gap-2">
                  <button
                    v-for="skill in visibleSkills"
                    :key="skill"
                    type="button"
                    :disabled="isSkillLimitReached && !selectedSkills.includes(skill)"
                    class="inline-flex items-center gap-2 rounded-xl px-3 py-1.5 text-xs font-semibold border transition-all select-none"
                    :class="
                      selectedSkills.includes(skill)
                        ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40 shadow-sm shadow-emerald-950/50 cursor-pointer'
                        : isSkillLimitReached
                          ? 'bg-slate-900/50 text-slate-600 border-slate-800/60 opacity-40 cursor-not-allowed'
                          : 'bg-slate-900/90 text-slate-400 border-slate-800 hover:border-slate-700 hover:text-slate-200 cursor-pointer'
                    "
                    @click="toggleSkill(skill)"
                  >
                    <span
                      class="w-3.5 h-3.5 rounded flex items-center justify-center border transition-colors"
                      :class="
                        selectedSkills.includes(skill)
                          ? 'bg-emerald-500 border-emerald-400 text-slate-950'
                          : 'border-slate-600 bg-slate-950'
                      "
                    >
                      <svg
                        v-if="selectedSkills.includes(skill)"
                        class="w-2.5 h-2.5"
                        fill="none"
                        viewBox="0 0 24 24"
                        stroke="currentColor"
                        stroke-width="3"
                      >
                        <path stroke-linecap="round" stroke-linejoin="round" d="M5 13l4 4L19 7" />
                      </svg>
                    </span>
                    <span>{{ skill }}</span>
                  </button>
                </div>

                <div v-if="availableSkills.length > 18" class="pt-1">
                  <button
                    type="button"
                    class="text-xs font-medium text-indigo-400 hover:text-indigo-300 cursor-pointer"
                    @click="showAllSkills = !showAllSkills"
                  >
                    {{ showAllSkills ? 'Pokaż mniej umiejętności ▲' : `Pokaż wszystkie (${availableSkills.length}) ze słownika ML ▼` }}
                  </button>
                </div>
              </div>

              <!-- Reaktywne podsumowanie aktywnego profilu -->
              <div class="rounded-xl bg-slate-950/70 border border-slate-800/90 p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div class="flex flex-wrap items-center gap-2.5">
                  <span class="text-xs uppercase tracking-wider font-semibold text-slate-400 mr-1">
                    Aktywny profil:
                  </span>
                  <span class="inline-flex items-center rounded-lg bg-indigo-500/15 px-3 py-1 text-xs font-semibold text-indigo-300 border border-indigo-500/30">
                    {{ formatSeniorityLabel(selectedExperience) }}
                  </span>
                  <span class="inline-flex items-center rounded-lg bg-violet-500/15 px-3 py-1 text-xs font-semibold text-violet-300 border border-violet-500/30">
                    {{ formatCategoryLabel(selectedCategory) }}
                  </span>
                  <span class="inline-flex items-center rounded-lg bg-slate-800/90 px-3 py-1 text-xs font-medium text-slate-300 border border-slate-700">
                    {{ selectedWorkMode.toUpperCase() }} &bull; {{ selectedLocation }} &bull; {{ selectedContract.toUpperCase() }}
                  </span>
                </div>

                <div class="flex items-center gap-2 text-xs text-slate-400">
                  <span>Rozpoznane w modelu:</span>
                  <span class="font-bold text-emerald-400">
                    {{ prediction.matched_skills?.length || 0 }} / {{ selectedSkills.length }}
                  </span>
                </div>
              </div>
            </form>

            <!-- Sekcja dolna: Estymowane widełki rynkowe + Wykres ML -->
            <section
              aria-labelledby="estimated-range-title"
              class="mt-8 pt-8 border-t border-slate-800/90 space-y-8"
            >
              <!-- Duży, rzucający się w oczy panel z napisem 'Estymowane widełki rynkowe' -->
              <div class="relative rounded-2xl bg-gradient-to-br from-indigo-950/85 via-slate-900 to-violet-950/75 border border-indigo-500/40 p-6 sm:p-8 shadow-xl overflow-hidden">
                <div
                  class="pointer-events-none absolute -right-16 -top-16 w-64 h-64 bg-emerald-500/10 blur-3xl rounded-full"
                  aria-hidden="true"
                ></div>
                <div
                  class="pointer-events-none absolute -left-16 -bottom-16 w-64 h-64 bg-violet-500/15 blur-3xl rounded-full"
                  aria-hidden="true"
                ></div>

                <div class="relative flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                  <div class="space-y-2">
                    <span class="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                      <span
                        class="w-2 h-2 rounded-full bg-emerald-400"
                        :class="isLoading ? 'animate-ping' : ''"
                      ></span>
                      {{ isLoading ? 'Obliczanie przez model ML...' : `Predykcja: ${prediction.model_used}` }}
                    </span>
                    <h2 id="estimated-range-title" class="text-xl sm:text-2xl font-bold text-white tracking-tight">
                      Estymowane widełki rynkowe
                    </h2>
                    <p class="text-xs sm:text-sm text-slate-300 max-w-md">
                      Prognoza miesięczna
                      <strong class="text-white">{{ selectedContract === 'b2b' ? 'B2B netto' : 'UoP brutto' }}</strong>
                      wyznaczona przez model regresji na bazie ofert JustJoin.it.
                    </p>
                  </div>

                  <div class="flex flex-col lg:items-end justify-center">
                    <span class="text-xs uppercase tracking-wider text-slate-400 font-semibold">
                      Przedział miesięczny ({{ prediction.currency || 'PLN' }})
                    </span>
                    <div
                      class="mt-1 text-3xl sm:text-4xl lg:text-5xl font-extrabold tracking-tight bg-gradient-to-r from-emerald-300 via-emerald-400 to-violet-300 bg-clip-text text-transparent transition-opacity"
                      :class="isLoading ? 'opacity-60' : 'opacity-100'"
                    >
                      {{ Math.round(prediction.salary_range_low).toLocaleString('pl-PL') }} PLN - {{ Math.round(prediction.salary_range_high).toLocaleString('pl-PL') }} PLN
                    </div>
                    <div class="mt-3 flex flex-wrap items-center gap-2 text-xs">
                      <span class="px-3 py-1 rounded-lg bg-slate-900/90 border border-emerald-500/30 text-slate-200">
                        Estymowana średnia:
                        <strong class="text-emerald-300">
                          {{ Math.round(prediction.predicted_salary_monthly).toLocaleString('pl-PL') }} PLN
                        </strong>
                      </span>
                      <span class="px-3 py-1 rounded-lg bg-slate-900/90 border border-slate-700/80 text-slate-300">
                        Wpływ wybranych skilli:
                        <strong :class="stackTotalImpact >= 0 ? 'text-violet-300' : 'text-rose-300'">
                          {{ stackTotalImpact >= 0 ? '+' : '' }}{{ stackTotalImpact.toLocaleString('pl-PL') }} PLN
                        </strong>
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              <!-- Sekcja wykresów analitycznych (przełącznik: Wpływ umiejętności / Ważność cech / Rynek IT SQL) -->
              <div class="space-y-4">
                <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <h3 class="text-lg font-bold text-white tracking-tight">
                      {{
                        activeChartTab === 'skills'
                          ? 'Wpływ wybranych umiejętności na wycenę ML'
                          : activeChartTab === 'market'
                            ? 'Mediana zarobków wg doświadczenia (Baza SQL)'
                            : 'Najważniejsze cechy w modelu RandomForest (Feature Importance)'
                      }}
                    </h3>
                    <p class="text-xs sm:text-sm text-slate-400">
                      {{
                        activeChartTab === 'skills'
                          ? 'Wykres prezentuje realną zmianę estymacji (PLN) z endpointu /api/batch-predict po dodaniu każdej wybranej umiejętności.'
                          : activeChartTab === 'market'
                            ? `Agregacja zapytań SQL na tabeli cleaned_offers (${marketStats.db_engine}, ${marketStats.offers_valid_range.toLocaleString('pl-PL')} ofert po odcięciu anomalii).`
                            : 'Globalna ważność zmiennych z pliku models/metrics.json pokazująca, co najbardziej kształtuje stawki w branży IT.'
                      }}
                    </p>
                  </div>

                  <div class="inline-flex flex-wrap rounded-xl bg-slate-950 p-1 border border-slate-800 self-start sm:self-center shrink-0">
                    <button
                      type="button"
                      class="px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer"
                      :class="
                        activeChartTab === 'skills'
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                          : 'text-slate-400 hover:text-slate-200 border border-transparent'
                      "
                      @click="activeChartTab = 'skills'"
                    >
                      Wpływ umiejętności
                    </button>
                    <button
                      type="button"
                      class="px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer"
                      :class="
                        activeChartTab === 'importance'
                          ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30'
                          : 'text-slate-400 hover:text-slate-200 border border-transparent'
                      "
                      @click="activeChartTab = 'importance'"
                    >
                      Ważność cech ML
                    </button>
                    <button
                      type="button"
                      class="px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer"
                      :class="
                        activeChartTab === 'market'
                          ? 'bg-sky-500/20 text-sky-300 border border-sky-500/30'
                          : 'text-slate-400 hover:text-slate-200 border border-transparent'
                      "
                      @click="activeChartTab = 'market'"
                    >
                      Rynek IT (Baza SQL)
                    </button>
                  </div>
                </div>

                <div class="rounded-xl bg-slate-950/80 border border-slate-800/90 p-4 sm:p-6">
                  <div class="h-72 sm:h-80 w-full">
                    <Bar :data="activeChartData" :options="activeChartOptions" />
                  </div>

                  <div class="mt-5 pt-4 border-t border-slate-800/70 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
                    <div v-if="activeChartTab === 'skills'" class="flex flex-wrap items-center gap-4">
                      <span class="inline-flex items-center gap-2">
                        <span class="w-3 h-3 rounded-sm bg-violet-500 border border-violet-400"></span>
                        <span class="text-slate-300 font-medium">Łączny wpływ stacku</span>
                      </span>
                      <span class="inline-flex items-center gap-2">
                        <span class="w-3 h-3 rounded-sm bg-emerald-500 border border-emerald-400"></span>
                        <span class="text-slate-300 font-medium">Dodatni wpływ umiejętności (+PLN)</span>
                      </span>
                    </div>
                    <div v-else-if="activeChartTab === 'market'" class="flex flex-wrap items-center gap-4">
                      <span class="inline-flex items-center gap-2">
                        <span class="w-3 h-3 rounded-sm bg-sky-400 border border-sky-300"></span>
                        <span class="text-slate-300 font-medium">Duża próba ofert (Junior / Mid / Senior / Manager)</span>
                      </span>
                      <span class="inline-flex items-center gap-2">
                        <span class="w-3 h-3 rounded-sm bg-amber-400 border border-amber-300"></span>
                        <span class="text-slate-300 font-medium">Mała próba w danych (Intern: 6, C-Level: 23)</span>
                      </span>
                    </div>
                    <div v-else class="flex flex-wrap items-center gap-4">
                      <span class="inline-flex items-center gap-2">
                        <span class="w-3 h-3 rounded-sm bg-emerald-500 border border-emerald-400"></span>
                        <span class="text-slate-300 font-medium">Cecha dominująca</span>
                      </span>
                      <span class="inline-flex items-center gap-2">
                        <span class="w-3 h-3 rounded-sm bg-indigo-500 border border-indigo-400"></span>
                        <span class="text-slate-300 font-medium">Pozostałe TOP 10 cech modelu</span>
                      </span>
                    </div>
                    <span class="text-[11px] text-slate-500">
                      {{ apiOnline ? `Dane na żywo z FastAPI + Baza SQL: ${marketStats.db_engine}` : 'Tryb offline — uruchom uvicorn src.backend.main:app' }}
                    </span>
                  </div>
                </div>
              </div>

              <!-- Sekcja: Wnioski z analizy rynku IT (Etap 6 sylabusa) -->
              <div class="rounded-xl bg-slate-950/70 border border-slate-800/90 p-5 sm:p-6 space-y-4">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <h3 class="text-base font-bold text-white tracking-tight">
                    Wnioski z analizy rynku IT (JustJoin.it)
                  </h3>
                  <span class="px-2.5 py-1 rounded-full text-[11px] font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">
                    Baza SQL: {{ marketStats.db_engine }} &bull; {{ marketStats.total_offers.toLocaleString('pl-PL') }} ofert
                  </span>
                </div>
                <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs text-slate-300 leading-relaxed">
                  <div class="rounded-lg bg-slate-900/70 border border-slate-800 p-3.5">
                    <div class="font-semibold text-emerald-300 mb-1">1. Jawność widełek i czystość danych</div>
                    Z {{ marketStats.total_offers.toLocaleString('pl-PL') }} pobranych ofert jawne widełki PLN posiada
                    {{ marketStats.offers_with_salary.toLocaleString('pl-PL') }} ({{ (100 - marketStats.hidden_salary_pct).toFixed(1) }}%).
                    Pozostałe {{ marketStats.hidden_salary_pct }}% ma ukrytą pensję — nie są sztucznie imputowane, a {{ (marketStats.offers_with_salary - marketStats.offers_valid_range) }} anomalii (&lt;3,5k / &gt;80k PLN) odcięto przed treningiem ML.
                  </div>
                  <div class="rounded-lg bg-slate-900/70 border border-slate-800 p-3.5">
                    <div class="font-semibold text-indigo-300 mb-1">2. Poziom doświadczenia kluczowym predyktorem</div>
                    Seniority odpowiada za ponad 51% ważności modelu RandomForest. Mediana rośnie wyraźnie:
                    Junior ({{ (marketStats.by_seniority?.junior?.median || 9000).toLocaleString('pl-PL') }} PLN) &rarr;
                    Mid ({{ (marketStats.by_seniority?.mid?.median || 19320).toLocaleString('pl-PL') }} PLN) &rarr;
                    Senior ({{ (marketStats.by_seniority?.senior?.median || 24780).toLocaleString('pl-PL') }} PLN).
                  </div>
                  <div class="rounded-lg bg-slate-900/70 border border-slate-800 p-3.5">
                    <div class="font-semibold text-violet-300 mb-1">3. Przewaga B2B oraz pracy zdalnej</div>
                    Kontrakty B2B stanowią 86% ofert z podaną stawką (mediana {{ (marketStats.by_contract?.b2b?.median || 23100).toLocaleString('pl-PL') }} PLN vs {{ (marketStats.by_contract?.uop?.median || 19000).toLocaleString('pl-PL') }} PLN na UoP).
                    Praca zdalna ({{ (marketStats.by_workplace?.remote?.median || 23520).toLocaleString('pl-PL') }} PLN) i hybrydowa są wyraźnie wyżej wyceniane niż biuro ({{ (marketStats.by_workplace?.office?.median || 15600).toLocaleString('pl-PL') }} PLN).
                  </div>
                  <div class="rounded-lg bg-slate-900/70 border border-slate-800 p-3.5">
                    <div class="font-semibold text-amber-300 mb-1">4. Ograniczenia małej próby (Intern / C-Level)</div>
                    Dla ról Intern (zaledwie {{ marketStats.by_seniority?.intern?.count || 6 }} ofert z jawną stawką) oraz C-Level ({{ marketStats.by_seniority?.c_level?.count || 23 }} oferty)
                    dane treningowe są nieliczne, dlatego model stosuje węższe, ostrożniejsze widełki dostosowane do typu stanowiska i umowy.
                  </div>
                </div>
              </div>
            </section>
          </div>
        </section>
      </div>
    </main>

    <!-- Stopka -->
    <footer class="border-t border-slate-900 py-5 px-4 text-center text-xs text-slate-500">
      IT Salary Predictor (AGH Analiza Danych) &copy; 2026 &bull; Vue 3 + Tailwind CSS + FastAPI ML
    </footer>
  </div>
</template>
