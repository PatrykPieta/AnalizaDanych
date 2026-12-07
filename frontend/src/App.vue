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

const MAX_SKILLS = 10

const DEFAULT_CATEGORIES = [
  'python', 'javascript', 'java', 'net', 'devops', 'data', 'ai', 'go', 'c',
  'mobile', 'testing', 'security', 'analytics', 'architecture', 'ux', 'pm',
  'admin', 'php', 'ruby', 'scala', 'erp', 'game', 'support', 'html', 'other',
]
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
  'Python', 'SQL', 'Docker', 'AWS', 'Kubernetes', 'TypeScript', 'JavaScript',
  'React', 'Vue', 'Node.js', 'Java', 'C#', 'PostgreSQL', 'Azure', 'GCP',
  'CI/CD', 'Linux', 'Git', 'Terraform', 'Kafka',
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
  intern: 'Intern',
  junior: 'Junior',
  mid: 'Mid',
  senior: 'Senior',
  manager: 'Manager',
  c_level: 'C-Level',
}

const WORKPLACE_LABELS = {
  remote: 'Zdalnie (Remote)',
  hybrid: 'Hybrydowo (Hybrid)',
  office: 'Biuro (Office)',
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

// Nawigacja główna
const activePageTab = ref('calculator') // 'calculator' | 'data' | 'ml'

// Opcje formularza
const categories = ref([...DEFAULT_CATEGORIES])
const seniorities = ref([...DEFAULT_SENIORITIES])
const workplaceTypes = ref([...DEFAULT_WORKPLACES])
const cities = ref([...DEFAULT_CITIES])
const availableSkills = ref([...DEFAULT_POPULAR_SKILLS])

// Stan formularza kalkulatora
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

// Status API
const apiOnline = ref(false)
const isLoading = ref(false)
const apiError = ref('')

// Wynik predykcji
const prediction = ref({
  predicted_salary_monthly: 19200,
  salary_range_low: 17300,
  salary_range_high: 21100,
  currency: 'PLN',
  contract_type: 'B2B',
  matched_skills: ['Python', 'Docker', 'AWS', 'SQL'],
  model_used: 'RandomForest',
})

const skillImpacts = ref([
  { label: 'Python', value: 1200 },
  { label: 'Docker', value: 700 },
  { label: 'AWS', value: 1100 },
  { label: 'SQL', value: 600 },
])
const stackTotalImpact = ref(3600)

// Metryki ML (z GET /api/metrics)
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
  models_benchmarked: {
    Ridge: { r2_score: 0.3433, rmse_pln: 6012.04, mae_pln: 4181.63, median_ae_pln: 3178.38, mape_pct: 19.21 },
    RandomForest: { r2_score: 0.4299, rmse_pln: 5601.86, mae_pln: 3890.12, median_ae_pln: 2890.96, mape_pct: 18.01 },
    XGBoost: { r2_score: 0.4196, rmse_pln: 5652.1, mae_pln: 3913.8, median_ae_pln: 2903.22, mape_pct: 18.11 },
  },
})

// Statystyki z bazy SQL (z GET /api/market-stats)
const marketStats = ref({
  db_engine: 'SQLite',
  total_offers: 10233,
  offers_with_salary: 4198,
  offers_valid_range: 4109,
  hidden_salary_pct: 59.0,
  by_seniority: {
    intern: { count: 6, median: 6950, mean: 6319 },
    junior: { count: 144, median: 9000, mean: 9712 },
    mid: { count: 1471, median: 19500, mean: 19643 },
    senior: { count: 2305, median: 24780, mean: 25450 },
    manager: { count: 160, median: 26040, mean: 27084 },
    c_level: { count: 23, median: 35000, mean: 36338 },
  },
  by_contract: {
    b2b: { count: 3538, median: 23492, mean: 23336 },
    uop: { count: 571, median: 19000, mean: 20318 },
  },
  by_workplace: {
    remote: { count: 1917, median: 23520, mean: 23779 },
    hybrid: { count: 2063, median: 22500, mean: 22444 },
    office: { count: 129, median: 15900, mean: 17641 },
  },
  top_skills: [
    { skill: 'Python', count: 1868 },
    { skill: 'SQL', count: 1858 },
    { skill: 'Java', count: 1352 },
    { skill: 'CI/CD', count: 1060 },
    { skill: 'Azure', count: 768 },
    { skill: 'Kubernetes', count: 741 },
    { skill: 'REST API', count: 645 },
    { skill: 'AWS', count: 643 },
    { skill: 'Jira', count: 628 },
    { skill: 'Agile', count: 606 },
    { skill: 'Docker', count: 585 },
    { skill: 'Linux', count: 547 },
  ],
  by_category: [
    { category: 'architecture', count: 223, median: 29400 },
    { category: 'erp', count: 159, median: 25200 },
    { category: 'devops', count: 306, median: 24780 },
    { category: 'security', count: 185, median: 24500 },
    { category: 'python', count: 213, median: 24360 },
    { category: 'data', count: 568, median: 24360 },
    { category: 'mobile', count: 80, median: 23928 },
    { category: 'javascript', count: 160, median: 23811 },
    { category: 'c', count: 40, median: 23770 },
    { category: 'java', count: 490, median: 23700 },
  ],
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

  const predicted = Math.round(((rawBase + totalSkills) * contractMult) / 100) * 100
  const pct = selectedContract.value === 'uop' ? 0.14 : 0.1
  const margin = Math.min(3900, Math.max(800, Math.round((predicted * pct) / 100) * 100))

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

    if (selectedSkills.value.length > 0) {
      const offers = [
        { ...payload, skills: [] },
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

// Wspólna pomocnicza konfiguracja jasnych wykresów
const makeLightBarOptions = ({ unit = 'PLN', prefixPlus = false, countTooltip = false } = {}) => ({
  responsive: true,
  maintainAspectRatio: false,
  animation: { duration: 250 },
  plugins: {
    legend: { display: false },
    tooltip: {
      backgroundColor: '#0f172a',
      titleColor: '#f8fafc',
      bodyColor: '#e2e8f0',
      padding: 10,
      cornerRadius: 6,
      callbacks: {
        label: (context) => {
          const raw = Number(context.raw || 0)
          const sign = prefixPlus && raw > 0 ? '+' : ''
          const formatted = unit === '%' ? `${raw.toFixed(2)}%` : `${sign}${raw.toLocaleString('pl-PL')} ${unit}`
          if (countTooltip && context.dataset?.counts) {
            const cnt = context.dataset.counts[context.dataIndex] ?? 0
            return ` ${formatted} (${cnt.toLocaleString('pl-PL')} ofert)`
          }
          return ` ${formatted}`
        },
      },
    },
  },
  scales: {
    x: {
      grid: { display: false },
      ticks: { color: '#334155', font: { size: 11, weight: '600' } },
      border: { color: '#cbd5e1' },
    },
    y: {
      beginAtZero: true,
      grid: { color: '#e2e8f0' },
      ticks: {
        color: '#475569',
        font: { size: 11 },
        callback: (value) => {
          const num = Number(value)
          if (unit === '%') return `${num}%`
          if (unit === 'ofert') return num.toLocaleString('pl-PL')
          return `${prefixPlus && num > 0 ? '+' : ''}${num.toLocaleString('pl-PL')} PLN`
        },
      },
      border: { display: false },
    },
  },
})

// Zakładka 1: Wykres wpływu wybranych umiejętności
const skillsChartData = computed(() => {
  const items = [
    { label: 'Łączny stack', value: stackTotalImpact.value, isTotal: true },
    ...skillImpacts.value.map((s) => ({ label: s.label, value: s.value, isTotal: false })),
  ]
  return {
    labels: items.map((i) => i.label),
    datasets: [
      {
        label: 'Wpływ (PLN)',
        data: items.map((i) => i.value),
        backgroundColor: items.map((i) => (i.isTotal ? '#1e40af' : '#2563eb')),
        borderRadius: 4,
        maxBarThickness: 48,
      },
    ],
  }
})
const skillsChartOptions = computed(() => makeLightBarOptions({ unit: 'PLN', prefixPlus: true }))

// Zakładka 2 (Dane i oferty): 4 wykresy z bazy SQL
const seniorityMarketChartData = computed(() => {
  const bySen = marketStats.value?.by_seniority || {}
  const order = ['intern', 'junior', 'mid', 'senior', 'manager', 'c_level'].filter((k) => bySen[k])
  return {
    labels: order.map((k) => formatSeniorityLabel(k)),
    datasets: [
      {
        label: 'Mediana (PLN)',
        data: order.map((k) => Number(bySen[k]?.median || 0)),
        counts: order.map((k) => Number(bySen[k]?.count || 0)),
        backgroundColor: order.map((k) => (k === 'intern' || k === 'c_level' ? '#d97706' : '#2563eb')),
        borderRadius: 4,
        maxBarThickness: 44,
      },
    ],
  }
})
const seniorityMarketChartOptions = computed(() => makeLightBarOptions({ unit: 'PLN', countTooltip: true }))

const topSkillsChartData = computed(() => {
  const list = marketStats.value?.top_skills || []
  return {
    labels: list.map((item) => item.skill),
    datasets: [
      {
        label: 'Liczba ofert',
        data: list.map((item) => Number(item.count || 0)),
        backgroundColor: '#0f766e',
        borderRadius: 4,
        maxBarThickness: 40,
      },
    ],
  }
})
const topSkillsChartOptions = computed(() => makeLightBarOptions({ unit: 'ofert' }))

const contractWorkplaceChartData = computed(() => {
  const byC = marketStats.value?.by_contract || {}
  const byW = marketStats.value?.by_workplace || {}
  const entries = [
    { label: 'Umowa B2B', ...(byC.b2b || { median: 0, count: 0 }) },
    { label: 'Umowa UoP', ...(byC.uop || { median: 0, count: 0 }) },
    { label: 'Zdalnie', ...(byW.remote || { median: 0, count: 0 }) },
    { label: 'Hybrydowo', ...(byW.hybrid || { median: 0, count: 0 }) },
    { label: 'Biuro', ...(byW.office || { median: 0, count: 0 }) },
  ]
  return {
    labels: entries.map((e) => e.label),
    datasets: [
      {
        label: 'Mediana (PLN)',
        data: entries.map((e) => Number(e.median || 0)),
        counts: entries.map((e) => Number(e.count || 0)),
        backgroundColor: ['#2563eb', '#64748b', '#0f766e', '#0d9488', '#94a3b8'],
        borderRadius: 4,
        maxBarThickness: 48,
      },
    ],
  }
})
const contractWorkplaceChartOptions = computed(() => makeLightBarOptions({ unit: 'PLN', countTooltip: true }))

const categoryMarketChartData = computed(() => {
  const list = marketStats.value?.by_category || []
  return {
    labels: list.map((item) => formatCategoryLabel(item.category)),
    datasets: [
      {
        label: 'Mediana (PLN)',
        data: list.map((item) => Number(item.median || 0)),
        counts: list.map((item) => Number(item.count || 0)),
        backgroundColor: '#334155',
        borderRadius: 4,
        maxBarThickness: 40,
      },
    ],
  }
})
const categoryMarketChartOptions = computed(() => makeLightBarOptions({ unit: 'PLN', countTooltip: true }))

// Zakładka 3 (Uczenie maszynowe): porównanie modeli + ważność cech
const modelBenchmarkRows = computed(() => {
  const bench = modelMetrics.value?.models_benchmarked || {}
  return Object.entries(bench).map(([name, m]) => ({
    name,
    isBest: name === modelMetrics.value?.best_model,
    ...m,
  }))
})

const modelComparisonChartData = computed(() => {
  const rows = modelBenchmarkRows.value
  return {
    labels: rows.map((r) => r.name),
    datasets: [
      {
        label: 'MAE (PLN)',
        data: rows.map((r) => Number(r.mae_pln || 0)),
        backgroundColor: rows.map((r) => (r.isBest ? '#2563eb' : '#94a3b8')),
        borderRadius: 4,
        maxBarThickness: 64,
      },
    ],
  }
})
const modelComparisonChartOptions = computed(() => makeLightBarOptions({ unit: 'PLN' }))

const importanceChartData = computed(() => {
  const entries = Object.entries(modelMetrics.value?.top_features || {}).slice(0, 10)
  return {
    labels: entries.map(([k]) => formatFeatureName(k)),
    datasets: [
      {
        label: 'Ważność (%)',
        data: entries.map(([, v]) => Number((v * 100).toFixed(2))),
        backgroundColor: entries.map((_, idx) => (idx === 0 ? '#2563eb' : '#64748b')),
        borderRadius: 4,
        maxBarThickness: 44,
      },
    ],
  }
})
const importanceChartOptions = computed(() => makeLightBarOptions({ unit: '%' }))
</script>

<template>
  <div class="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans">
    <!-- Prosty nagłówek -->
    <header class="bg-white border-b border-slate-200">
      <div class="max-w-6xl mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 class="text-xl font-bold text-slate-900 tracking-tight">
            Analiza Wynagrodzeń IT
          </h1>
          <p class="text-xs text-slate-500 mt-0.5">
            JustJoin.it ({{ marketStats.total_offers.toLocaleString('pl-PL') }} ofert) &bull; Projekt Analiza Danych AGH
          </p>
        </div>

        <div class="flex items-center gap-3">
          <span
            class="inline-flex items-center gap-2 px-3 py-1 rounded-md border text-xs font-medium"
            :class="
              apiOnline
                ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                : 'bg-amber-50 border-amber-200 text-amber-800'
            "
          >
            <span
              class="w-2 h-2 rounded-full"
              :class="apiOnline ? 'bg-emerald-600' : 'bg-amber-500'"
            ></span>
            {{ apiOnline ? `API Online (${modelMetrics.best_model})` : 'Tryb offline (lokalna estymacja)' }}
          </span>

          <a
            href="http://localhost:8000/docs"
            target="_blank"
            rel="noopener noreferrer"
            class="px-3 py-1 rounded-md border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors"
          >
            Dokumentacja API
          </a>
        </div>
      </div>

      <!-- Główne zakładki nawigacji -->
      <div class="max-w-6xl mx-auto px-4 sm:px-6 flex gap-6 border-t border-slate-100">
        <button
          type="button"
          class="py-3 text-sm font-semibold border-b-2 transition-colors cursor-pointer"
          :class="
            activePageTab === 'calculator'
              ? 'border-blue-600 text-blue-700'
              : 'border-transparent text-slate-600 hover:text-slate-900'
          "
          @click="activePageTab = 'calculator'"
        >
          Kalkulator wynagrodzeń
        </button>
        <button
          type="button"
          class="py-3 text-sm font-semibold border-b-2 transition-colors cursor-pointer"
          :class="
            activePageTab === 'data'
              ? 'border-blue-600 text-blue-700'
              : 'border-transparent text-slate-600 hover:text-slate-900'
          "
          @click="activePageTab = 'data'"
        >
          Dane i oferty (Baza SQL)
        </button>
        <button
          type="button"
          class="py-3 text-sm font-semibold border-b-2 transition-colors cursor-pointer"
          :class="
            activePageTab === 'ml'
              ? 'border-blue-600 text-blue-700'
              : 'border-transparent text-slate-600 hover:text-slate-900'
          "
          @click="activePageTab = 'ml'"
        >
          Uczenie maszynowe (ML)
        </button>
      </div>
    </header>

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-6 space-y-6">
      <!-- Ostrzeżenie gdy API jest offline -->
      <div
        v-if="!apiOnline && apiError"
        class="rounded-lg bg-amber-50 border border-amber-200 px-4 py-3 text-xs text-amber-900 flex items-center justify-between gap-4"
      >
        <span>{{ apiError }}</span>
        <button
          type="button"
          class="shrink-0 px-3 py-1 rounded bg-white border border-amber-300 font-medium hover:bg-amber-100 cursor-pointer"
          @click="loadInitialData"
        >
          Ponów połączenie
        </button>
      </div>

      <!-- ================================================================ -->
      <!-- ZAKŁADKA 1: KALKULATOR WYNAGRODZEŃ                               -->
      <!-- ================================================================ -->
      <div v-if="activePageTab === 'calculator'" class="space-y-6">
        <section class="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 space-y-6">
          <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
            <div>
              <h2 class="text-lg font-bold text-slate-900">Kalkulator Wynagrodzeń IT</h2>
              <p class="text-xs text-slate-500 mt-0.5">
                Wybierz parametry profilu stanowiska — wycena obliczana przez model {{ prediction.model_used }}.
              </p>
            </div>

            <div class="inline-flex rounded-md bg-slate-100 p-1 border border-slate-200 self-start">
              <button
                type="button"
                class="px-3.5 py-1.5 rounded text-xs font-semibold transition-colors cursor-pointer"
                :class="
                  selectedContract === 'b2b'
                    ? 'bg-white text-blue-700 shadow-xs border border-slate-200'
                    : 'text-slate-600 hover:text-slate-900'
                "
                @click="selectedContract = 'b2b'"
              >
                B2B (netto)
              </button>
              <button
                type="button"
                class="px-3.5 py-1.5 rounded text-xs font-semibold transition-colors cursor-pointer"
                :class="
                  selectedContract === 'uop'
                    ? 'bg-white text-blue-700 shadow-xs border border-slate-200'
                    : 'text-slate-600 hover:text-slate-900'
                "
                @click="selectedContract = 'uop'"
              >
                UoP (brutto)
              </button>
            </div>
          </div>

          <form class="space-y-5" @submit.prevent>
            <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div>
                <label for="experience-select" class="block text-xs font-semibold text-slate-700 mb-1.5">
                  Poziom doświadczenia
                </label>
                <select
                  id="experience-select"
                  v-model="selectedExperience"
                  class="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  <option v-for="level in seniorities" :key="level" :value="level">
                    {{ formatSeniorityLabel(level) }}
                  </option>
                </select>
              </div>

              <div>
                <label for="category-select" class="block text-xs font-semibold text-slate-700 mb-1.5">
                  Główna technologia / kategoria
                </label>
                <select
                  id="category-select"
                  v-model="selectedCategory"
                  class="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  <option v-for="cat in categories" :key="cat" :value="cat">
                    {{ formatCategoryLabel(cat) }}
                  </option>
                </select>
              </div>

              <div>
                <label for="workmode-select" class="block text-xs font-semibold text-slate-700 mb-1.5">
                  Tryb pracy
                </label>
                <select
                  id="workmode-select"
                  v-model="selectedWorkMode"
                  class="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  <option v-for="mode in workplaceTypes" :key="mode" :value="mode">
                    {{ formatWorkplaceLabel(mode) }}
                  </option>
                </select>
              </div>

              <div>
                <label for="location-select" class="block text-xs font-semibold text-slate-700 mb-1.5">
                  Lokalizacja
                </label>
                <select
                  id="location-select"
                  v-model="selectedLocation"
                  class="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  <option v-for="city in cities" :key="city" :value="city">
                    {{ city }}
                  </option>
                </select>
              </div>
            </div>

            <div>
              <label for="job-title-input" class="block text-xs font-semibold text-slate-700 mb-1.5">
                Tytuł stanowiska
                <span class="font-normal text-slate-500">(opcjonalnie — rozpoznawane są słowa np. Lead, Architect, Cloud, QA, AI)</span>
              </label>
              <input
                id="job-title-input"
                v-model="jobTitle"
                type="text"
                placeholder="np. Senior Python Backend Developer, Lead Cloud Architect..."
                class="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder-slate-400 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <!-- Umiejętności -->
            <div class="rounded-md bg-slate-50 border border-slate-200 p-4 space-y-3">
              <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div class="flex flex-wrap items-center gap-2">
                  <span class="text-xs font-semibold uppercase tracking-wide text-slate-700">
                    Kluczowe umiejętności
                  </span>
                  <span
                    class="px-2 py-0.5 rounded text-xs font-semibold border"
                    :class="
                      isSkillLimitReached
                        ? 'bg-amber-50 text-amber-800 border-amber-300'
                        : 'bg-white text-slate-700 border-slate-300'
                    "
                  >
                    {{ selectedSkills.length }} / {{ MAX_SKILLS }}
                  </span>
                  <span class="px-2 py-0.5 rounded text-xs font-medium bg-blue-50 text-blue-800 border border-blue-200">
                    +{{ stackTotalImpact.toLocaleString('pl-PL') }} PLN wpływ stacku
                  </span>
                </div>

                <div class="flex items-center gap-2">
                  <input
                    v-model="customSkillInput"
                    type="text"
                    :disabled="isSkillLimitReached"
                    placeholder="Dodaj własną technologię..."
                    class="w-48 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900 placeholder-slate-400 focus:border-blue-600 focus:outline-none disabled:bg-slate-100 disabled:text-slate-400"
                    @keydown.enter.prevent="addCustomSkill"
                  />
                  <button
                    type="button"
                    :disabled="isSkillLimitReached"
                    class="px-3 py-1.5 rounded-md text-xs font-semibold bg-slate-800 text-white hover:bg-slate-700 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                    @click="addCustomSkill"
                  >
                    Dodaj
                  </button>
                </div>
              </div>

              <p v-if="isSkillLimitReached" class="text-xs text-amber-800 font-medium">
                Osiągnięto limit 10 umiejętności (maksimum w danych treningowych JustJoin.it). Odznacz jedną, aby dodać kolejną.
              </p>

              <div class="flex flex-wrap gap-1.5">
                <button
                  v-for="skill in visibleSkills"
                  :key="skill"
                  type="button"
                  :disabled="isSkillLimitReached && !selectedSkills.includes(skill)"
                  class="px-2.5 py-1 rounded text-xs font-medium border transition-colors select-none"
                  :class="
                    selectedSkills.includes(skill)
                      ? 'bg-blue-600 text-white border-blue-600 cursor-pointer'
                      : isSkillLimitReached
                        ? 'bg-slate-100 text-slate-400 border-slate-200 cursor-not-allowed'
                        : 'bg-white text-slate-700 border-slate-300 hover:border-slate-400 cursor-pointer'
                  "
                  @click="toggleSkill(skill)"
                >
                  {{ skill }}
                </button>
              </div>

              <div v-if="availableSkills.length > 18">
                <button
                  type="button"
                  class="text-xs font-medium text-blue-700 hover:underline cursor-pointer"
                  @click="showAllSkills = !showAllSkills"
                >
                  {{ showAllSkills ? 'Pokaż mniej umiejętności' : `Pokaż wszystkie (${availableSkills.length}) ze słownika modelu` }}
                </button>
              </div>
            </div>
          </form>

          <!-- Wynik kalkulatora -->
          <div class="rounded-lg bg-slate-900 text-white p-5 sm:p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <div class="text-xs uppercase tracking-wide text-slate-400 font-semibold">
                Estymowane widełki rynkowe ({{ selectedContract === 'b2b' ? 'B2B netto' : 'UoP brutto' }})
              </div>
              <div class="text-2xl sm:text-3xl font-bold mt-1" :class="isLoading ? 'opacity-60' : ''">
                {{ Math.round(prediction.salary_range_low).toLocaleString('pl-PL') }} – {{ Math.round(prediction.salary_range_high).toLocaleString('pl-PL') }} PLN
              </div>
              <div class="text-xs text-slate-300 mt-1.5">
                {{ formatSeniorityLabel(selectedExperience) }} &bull; {{ formatCategoryLabel(selectedCategory) }} &bull;
                {{ selectedWorkMode.toUpperCase() }} &bull; {{ selectedLocation }}
              </div>
            </div>

            <div class="flex flex-wrap gap-3 text-xs">
              <div class="rounded-md bg-slate-800 border border-slate-700 px-3.5 py-2">
                <div class="text-slate-400">Estymowana średnia</div>
                <div class="text-base font-bold text-white mt-0.5">
                  {{ Math.round(prediction.predicted_salary_monthly).toLocaleString('pl-PL') }} PLN
                </div>
              </div>
              <div class="rounded-md bg-slate-800 border border-slate-700 px-3.5 py-2">
                <div class="text-slate-400">Wpływ skilli</div>
                <div class="text-base font-bold text-blue-300 mt-0.5">
                  +{{ stackTotalImpact.toLocaleString('pl-PL') }} PLN
                </div>
              </div>
              <div class="rounded-md bg-slate-800 border border-slate-700 px-3.5 py-2">
                <div class="text-slate-400">Rozpoznane w modelu</div>
                <div class="text-base font-bold text-white mt-0.5">
                  {{ prediction.matched_skills?.length || 0 }} / {{ selectedSkills.length }}
                </div>
              </div>
            </div>
          </div>
        </section>

        <!-- Wykres wpływu wybranych umiejętności -->
        <section class="bg-white border border-slate-200 rounded-lg p-5 sm:p-6">
          <div class="mb-4">
            <h3 class="text-base font-bold text-slate-900">
              Wpływ wybranych umiejętności na wycenę (+PLN)
            </h3>
            <p class="text-xs text-slate-500 mt-0.5">
              Wyliczany na żywo przez endpoint /api/batch-predict dla aktywnego profilu kandydata.
            </p>
          </div>
          <div class="h-72 w-full">
            <Bar :data="skillsChartData" :options="skillsChartOptions" />
          </div>
        </section>
      </div>

      <!-- ================================================================ -->
      <!-- ZAKŁADKA 2: DANE I OFERTY (BAZA SQL)                             -->
      <!-- ================================================================ -->
      <div v-else-if="activePageTab === 'data'" class="space-y-6">
        <!-- 4 proste karty liczbowe -->
        <section class="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Wszystkie pobrane oferty</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">
              {{ marketStats.total_offers.toLocaleString('pl-PL') }}
            </div>
            <div class="text-xs text-slate-500 mt-1">18 kategorii JustJoin.it</div>
          </div>
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Oferty z jawną stawką PLN</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">
              {{ marketStats.offers_with_salary.toLocaleString('pl-PL') }}
            </div>
            <div class="text-xs text-slate-500 mt-1">
              {{ (100 - marketStats.hidden_salary_pct).toFixed(1) }}% jawnych / {{ marketStats.hidden_salary_pct }}% ukrytych
            </div>
          </div>
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Czysty zbiór do analizy i ML</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">
              {{ marketStats.offers_valid_range.toLocaleString('pl-PL') }}
            </div>
            <div class="text-xs text-slate-500 mt-1">
              Odcięto {{ marketStats.offers_with_salary - marketStats.offers_valid_range }} anomalii (&lt;3,5k / &gt;80k)
            </div>
          </div>
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Relacyjna baza danych</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">{{ marketStats.db_engine }}</div>
            <div class="text-xs text-slate-500 mt-1">Zapytania SQL na cleaned_offers</div>
          </div>
        </section>

        <!-- Siatka 2x2 wykresów z danych i ofert -->
        <section class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="bg-white border border-slate-200 rounded-lg p-5">
            <h3 class="text-sm font-bold text-slate-900">
              Mediana zarobków wg poziomu doświadczenia (PLN/mies.)
            </h3>
            <p class="text-xs text-slate-500 mt-0.5 mb-4">
              Pomarańczowe słupki oznaczają małą próbę (Intern: 6 ofert, C-Level: 23 oferty).
            </p>
            <div class="h-64 w-full">
              <Bar :data="seniorityMarketChartData" :options="seniorityMarketChartOptions" />
            </div>
          </div>

          <div class="bg-white border border-slate-200 rounded-lg p-5">
            <h3 class="text-sm font-bold text-slate-900">
              Top 12 najpopularniejszych technologii w ofertach
            </h3>
            <p class="text-xs text-slate-500 mt-0.5 mb-4">
              Zliczone z kolumny skills na całym zbiorze {{ marketStats.total_offers.toLocaleString('pl-PL') }} ofert po normalizacji nazw.
            </p>
            <div class="h-64 w-full">
              <Bar :data="topSkillsChartData" :options="topSkillsChartOptions" />
            </div>
          </div>

          <div class="bg-white border border-slate-200 rounded-lg p-5">
            <h3 class="text-sm font-bold text-slate-900">
              Porównanie formy umowy i trybu pracy (mediana PLN)
            </h3>
            <p class="text-xs text-slate-500 mt-0.5 mb-4">
              Kontrakty B2B stanowią 86% ofert z jawnymi widełkami; praca zdalna płaci wyraźnie więcej niż biurowa.
            </p>
            <div class="h-64 w-full">
              <Bar :data="contractWorkplaceChartData" :options="contractWorkplaceChartOptions" />
            </div>
          </div>

          <div class="bg-white border border-slate-200 rounded-lg p-5">
            <h3 class="text-sm font-bold text-slate-900">
              Top 10 najlepiej płatnych kategorii IT (mediana PLN)
            </h3>
            <p class="text-xs text-slate-500 mt-0.5 mb-4">
              Kategorie posiadające co najmniej 30 ofert z jawnymi widełkami w bazie SQL.
            </p>
            <div class="h-64 w-full">
              <Bar :data="categoryMarketChartData" :options="categoryMarketChartOptions" />
            </div>
          </div>
        </section>

        <!-- Wnioski z analizy danych -->
        <section class="bg-white border border-slate-200 rounded-lg p-5 sm:p-6">
          <h3 class="text-base font-bold text-slate-900 mb-3">Wnioski z analizy danych i ofert</h3>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs text-slate-700 leading-relaxed">
            <div class="p-3.5 rounded-md bg-slate-50 border border-slate-200">
              <div class="font-semibold text-slate-900 mb-1">1. Jawność stawek i obsługa braków</div>
              59% ogłoszeń ma ukryte wynagrodzenie — nie uzupełnialiśmy ich sztucznie średnimi, żeby nie zafałszować modelu. Dodatkowo odcięliśmy 89 błędnych stawek (godzinowe i roczne).
            </div>
            <div class="p-3.5 rounded-md bg-slate-50 border border-slate-200">
              <div class="font-semibold text-slate-900 mb-1">2. Wyraźna gradacja płac ze stażem</div>
              Mediana rośnie ponad dwukrotnie między Juniorem (9 000 PLN) a Midem (19 500 PLN), a dla Seniorów osiąga 24 780 PLN.
            </div>
            <div class="p-3.5 rounded-md bg-slate-50 border border-slate-200">
              <div class="font-semibold text-slate-900 mb-1">3. Przewaga B2B i pracy zdalnej</div>
              Oferty B2B (mediana 23 492 PLN) są wyższe od UoP (19 000 PLN), a praca zdalna (23 520 PLN) przewyższa stacjonarną (15 900 PLN).
            </div>
            <div class="p-3.5 rounded-md bg-slate-50 border border-slate-200">
              <div class="font-semibold text-slate-900 mb-1">4. Ograniczenie małych grup</div>
              Role Intern (6 ofert) i C-Level (23 oferty) mają bardzo mało ogłoszeń z jawną stawką, dlatego prognozy dla nich są obarczone większą niepewnością.
            </div>
          </div>
        </section>
      </div>

      <!-- ================================================================ -->
      <!-- ZAKŁADKA 3: UCZENIE MASZYNOWE (ML)                               -->
      <!-- ================================================================ -->
      <div v-else class="space-y-6">
        <!-- 4 karty metryk ML -->
        <section class="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Wybrany algorytm</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">{{ modelMetrics.best_model }}</div>
            <div class="text-xs text-slate-500 mt-1">180 drzew, cel w skali log1p</div>
          </div>
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">5-Fold CV R² (skala log)</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">
              {{ (modelMetrics.cv_r2_5fold?.mean ?? 0.5584).toFixed(3) }}
            </div>
            <div class="text-xs text-slate-500 mt-1">
              Odchylenie ±{{ (modelMetrics.cv_r2_5fold?.std ?? 0.0289).toFixed(3) }}
            </div>
          </div>
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Test R² (skala PLN)</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">
              {{ (modelMetrics.test_metrics?.r2_score ?? 0.4299).toFixed(3) }}
            </div>
            <div class="text-xs text-slate-500 mt-1">Zbiór testowy 20% (822 oferty)</div>
          </div>
          <div class="bg-white border border-slate-200 rounded-lg p-4">
            <div class="text-xs font-medium text-slate-500">Średni błąd MAE / MAPE</div>
            <div class="text-2xl font-bold text-slate-900 mt-1">
              {{ Math.round(modelMetrics.test_metrics?.mae_pln ?? 3890).toLocaleString('pl-PL') }} PLN
            </div>
            <div class="text-xs text-slate-500 mt-1">
              MAPE: {{ (modelMetrics.test_metrics?.mape_pct ?? 18.01).toFixed(1) }}% &bull; Mediana błędu: {{ Math.round(modelMetrics.test_metrics?.median_ae_pln ?? 2891).toLocaleString('pl-PL') }} PLN
            </div>
          </div>
        </section>

        <!-- 2 wykresy ML obok siebie -->
        <section class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="bg-white border border-slate-200 rounded-lg p-5">
            <h3 class="text-sm font-bold text-slate-900">
              Porównanie modeli regresji — błąd MAE (PLN, mniej = lepiej)
            </h3>
            <p class="text-xs text-slate-500 mt-0.5 mb-4">
              Zestawienie Ridge, RandomForest i XGBoost na tym samym zbiorze testowym (20%).
            </p>
            <div class="h-72 w-full">
              <Bar :data="modelComparisonChartData" :options="modelComparisonChartOptions" />
            </div>
          </div>

          <div class="bg-white border border-slate-200 rounded-lg p-5">
            <h3 class="text-sm font-bold text-slate-900">
              Ważność cech w modelu RandomForest (Top 10, %)
            </h3>
            <p class="text-xs text-slate-500 mt-0.5 mb-4">
              Ponad połowę decyzji modelu wyjaśnia poziom doświadczenia, następnie liczba skilli i słowa kluczowe z tytułu.
            </p>
            <div class="h-72 w-full">
              <Bar :data="importanceChartData" :options="importanceChartOptions" />
            </div>
          </div>
        </section>

        <!-- Tabela porównawcza modeli -->
        <section class="bg-white border border-slate-200 rounded-lg p-5 sm:p-6">
          <h3 class="text-base font-bold text-slate-900 mb-3">Szczegółowe metryki przetestowanych modeli</h3>
          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse text-sm">
              <thead>
                <tr class="border-b border-slate-200 text-xs uppercase text-slate-500">
                  <th class="py-2.5 pr-4">Model</th>
                  <th class="py-2.5 px-4">R² (test PLN)</th>
                  <th class="py-2.5 px-4">MAE (PLN)</th>
                  <th class="py-2.5 px-4">RMSE (PLN)</th>
                  <th class="py-2.5 px-4">Mediana błędu</th>
                  <th class="py-2.5 pl-4">MAPE (%)</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-slate-100">
                <tr
                  v-for="row in modelBenchmarkRows"
                  :key="row.name"
                  :class="row.isBest ? 'bg-blue-50/60 font-semibold text-slate-900' : 'text-slate-700'"
                >
                  <td class="py-2.5 pr-4">
                    {{ row.name }}
                    <span
                      v-if="row.isBest"
                      class="ml-2 px-2 py-0.5 text-[11px] rounded bg-blue-600 text-white font-medium"
                    >
                      Wybrany
                    </span>
                  </td>
                  <td class="py-2.5 px-4">{{ row.r2_score.toFixed(4) }}</td>
                  <td class="py-2.5 px-4">{{ Math.round(row.mae_pln).toLocaleString('pl-PL') }} PLN</td>
                  <td class="py-2.5 px-4">{{ Math.round(row.rmse_pln).toLocaleString('pl-PL') }} PLN</td>
                  <td class="py-2.5 px-4">{{ Math.round(row.median_ae_pln).toLocaleString('pl-PL') }} PLN</td>
                  <td class="py-2.5 pl-4">{{ row.mape_pct.toFixed(2) }}%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <!-- Metodologia -->
        <section class="bg-white border border-slate-200 rounded-lg p-5 sm:p-6">
          <h3 class="text-base font-bold text-slate-900 mb-3">Metodologia i dobór modelu</h3>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs text-slate-700 leading-relaxed">
            <div class="p-3.5 rounded-md bg-slate-50 border border-slate-200">
              <div class="font-semibold text-slate-900 mb-1">Dlaczego Random Forest zamiast sieci neuronowej?</div>
              Przy ~4 100 rekordach danych tabelarycznych z cechami binarnymi (One-Hot / Multi-Hot) sieci neuronowe łatwo się przeuczają i są „czarną skrzynką”. Random Forest osiąga lepszą generalizację, nie wymaga skalowania i daje czytelną ważność cech.
            </div>
            <div class="p-3.5 rounded-md bg-slate-50 border border-slate-200">
              <div class="font-semibold text-slate-900 mb-1">Skala logarytmiczna i kontrola spójności</div>
              Trening odbywa się na wartości <code class="px-1 bg-slate-200 rounded">log1p(salary)</code>, co stabilizuje wariancję dla wysokich stawek. W API wymusiliśmy dodatkowo limit 10 skilli oraz zróżnicowaną szerokość widełek wg stanowiska i umowy.
            </div>
          </div>
        </section>
      </div>
    </main>

    <footer class="bg-white border-t border-slate-200 py-4 px-4 text-center text-xs text-slate-500">
      Analiza Wynagrodzeń IT &bull; AGH 2026 &bull; Dane: JustJoin.it &bull; Baza: {{ marketStats.db_engine }} &bull; Model: {{ modelMetrics.best_model }}
    </footer>
  </div>
</template>
