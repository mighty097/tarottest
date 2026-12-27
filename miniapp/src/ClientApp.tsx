import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import spreadsRaw from '../../data/spreads.jsonl?raw'

type Spread = {
  id: string
  name_ru: string
  category: string
  cards: number
  when: string
  selectable?: boolean
  timeframe_required?: boolean
}

type ClientRequest = {
  id: number
  status_label: string
  status_message: string
  can_view_interpretation: boolean
  question: string
  spread_name?: string
  created_at: string
}

type MemoryState = {
  enabled: boolean
  items: {
    date: string
    spread: string
    topic: string
    cards: { card_id: string; card_name: string; orientation: 'upright' | 'reversed' }[]
    feedback: string
  }[]
}

type CreatedRequest = {
  id: number
  status_label: string
  status_message: string
  duplicate?: boolean
}

type ReadingPosition = {
  position_n: number
  position_title: string
  card_id: string
  card_name: string
  orientation: 'upright' | 'reversed'
  orientation_label: string
  meaning: string
  keywords: string[]
  art_line?: string | null
  arcana?: string | null
  suit?: string | null
}

type ReadingData = {
  text: string
  spread_name: string
  question: string
  positions: ReadingPosition[]
}

type EmbeddedReading = ReadingData & { version: 1; request_id: number }

function isEmbeddedReadingPayload(value: unknown): value is EmbeddedReading {
  if (!value || typeof value !== 'object') return false
  const payload = value as Record<string, unknown>
  if (
    payload.version !== 1
    || !Number.isSafeInteger(payload.request_id)
    || Number(payload.request_id) < 1
    || typeof payload.text !== 'string'
    || typeof payload.spread_name !== 'string'
    || typeof payload.question !== 'string'
    || !Array.isArray(payload.positions)
    || payload.positions.length < 1
    || payload.positions.length > 14
  ) return false
  return payload.positions.every((value) => {
    if (!value || typeof value !== 'object') return false
    const position = value as Record<string, unknown>
    return Number.isSafeInteger(position.position_n)
      && Number(position.position_n) > 0
      && typeof position.position_title === 'string'
      && typeof position.card_id === 'string'
      && typeof position.card_name === 'string'
      && (position.orientation === 'upright' || position.orientation === 'reversed')
      && typeof position.orientation_label === 'string'
      && typeof position.meaning === 'string'
      && Array.isArray(position.keywords)
      && position.keywords.every((keyword) => typeof keyword === 'string')
      && (position.art_line === undefined || position.art_line === null || typeof position.art_line === 'string')
      && (position.arcana === undefined || position.arcana === null || typeof position.arcana === 'string')
      && (position.suit === undefined || position.suit === null || typeof position.suit === 'string')
  })
}

async function decodeEmbeddedReading(token: string): Promise<EmbeddedReading> {
  if (!token.startsWith('v1.')) throw new Error('Формат ссылки на расклад не поддерживается.')
  if (token.length > 24500) throw new Error('Ссылка на расклад превышает допустимый размер.')
  if (typeof DecompressionStream === 'undefined') throw new Error('Этот браузер не поддерживает открытие такого расклада.')
  const encoded = token.slice(3).replace(/-/g, '+').replace(/_/g, '/')
  const binary = atob(encoded + '='.repeat((4 - encoded.length % 4) % 4))
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0))
  const stream = new Blob([bytes.buffer as ArrayBuffer]).stream().pipeThrough(new DecompressionStream('deflate'))
  const reader = stream.getReader()
  const chunks: Uint8Array[] = []
  let totalBytes = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    totalBytes += value.byteLength
    if (totalBytes > 262144) {
      await reader.cancel()
      throw new Error('Данные расклада превышают допустимый размер.')
    }
    chunks.push(value)
  }
  const jsonBytes = new Uint8Array(totalBytes)
  let offset = 0
  for (const chunk of chunks) {
    jsonBytes.set(chunk, offset)
    offset += chunk.byteLength
  }
  const payload: unknown = JSON.parse(new TextDecoder().decode(jsonBytes))
  if (!isEmbeddedReadingPayload(payload)) {
    throw new Error('Данные расклада повреждены или неполны.')
  }
  return payload
}

const DECK_ID = 'jane_austen'
const spreads = spreadsRaw.trim().split('\n').map((line) => JSON.parse(line) as Spread).filter((spread) => spread.selectable !== false)
const topics = ['отношения', 'работа', 'деньги', 'самопознание', 'другое']
const configuredApi = import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
const embeddedReadingToken = new URLSearchParams(window.location.hash.slice(1)).get('reading')
const hasEmbeddedReading = Boolean(embeddedReadingToken?.startsWith('v1.'))
const apiMode = !hasEmbeddedReading && (Boolean(configuredApi) || !window.location.hostname.endsWith('github.io'))
const API = configuredApi
  ? `${configuredApi}/api`
  : '/api'

const memoryFeedbackNames: Record<string, string> = {
  matched: 'совпало',
  partially: 'частично совпало',
  not_matched: 'не совпало',
  not_provided: 'не оценено',
}

function renderReadingText(value: string) {
  return value.split('\n').map((line, lineIndex, lines) => (
    <span key={lineIndex}>
      {line.split(/(\*\*.+?\*\*)/g).map((part, partIndex) =>
        part.startsWith('**') && part.endsWith('**') && part.length > 4
          ? <strong key={partIndex}>{part.slice(2, -2)}</strong>
          : part,
      )}
      {lineIndex < lines.length - 1 ? <br /> : null}
    </span>
  ))
}

function formatDate(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return 'Дата уточняется'
  return new Intl.DateTimeFormat('ru-RU', {
    day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit',
  }).format(date)
}

function statusTone(label: string) {
  if (/отправлена/i.test(label)) return 'sent'
  if (/помощь|остановлена/i.test(label)) return 'attention'
  if (/личное рассмотрение/i.test(label)) return 'private'
  return 'pending'
}

export default function ClientApp() {
  const tg = window.Telegram?.WebApp
  const initData = tg?.initData ?? ''
  const [view, setView] = useState<'new' | 'mine' | 'memory'>('new')
  const [mode, setMode] = useState<'question' | 'spread'>('question')
  const [question, setQuestion] = useState('')
  const [topic, setTopic] = useState('')
  const [spreadId, setSpreadId] = useState(spreads[0]?.id ?? '')
  const [timeframe, setTimeframe] = useState('')
  const [search, setSearch] = useState('')
  const [notice, setNotice] = useState(() => apiMode && !initData ? 'Откройте приложение через кнопку бота в Telegram, чтобы подтвердить ваш аккаунт.' : '')
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [isLoadingRequests, setIsLoadingRequests] = useState(false)
  const [requests, setRequests] = useState<ClientRequest[]>([])
  const [selectedRequestId, setSelectedRequestId] = useState<number | null>(null)
  const [readingText, setReadingText] = useState('')
  const [readingData, setReadingData] = useState<ReadingData | null>(null)
  const [hasOpenedReading, setHasOpenedReading] = useState(false)
  const [skipCardAnimation, setSkipCardAnimation] = useState(false)
  const [revealedCardIndexes, setRevealedCardIndexes] = useState<Set<number>>(() => new Set())
  const [selectedCardIndex, setSelectedCardIndex] = useState<number | null>(null)
  const [isLoadingReading, setIsLoadingReading] = useState(false)
  const [memory, setMemory] = useState<MemoryState>({ enabled: true, items: [] })
  const [isLoadingMemory, setIsLoadingMemory] = useState(false)
  const [isSavingMemory, setIsSavingMemory] = useState(false)
  const requestsInFlight = useRef(false)
  const initialReadingHandled = useRef(false)
  const revealedReadingIds = useRef(new Set<number>())
  const readingLoadToken = useRef(0)
  const embeddedReadingRef = useRef<EmbeddedReading | null>(null)
  const readingCardGridRef = useRef<HTMLDivElement | null>(null)
  const readingCardRefs = useRef(new Map<number, HTMLButtonElement>())

  const api = useCallback(async <T,>(path: string, init: RequestInit = {}): Promise<T> => {
    if (!initData) throw new Error('Откройте приложение через кнопку бота в Telegram, чтобы подтвердить ваш аккаунт.')
    let response: Response
    try {
      response = await fetch(`${API}${path}`, {
        ...init,
        headers: {
          'Content-Type': 'application/json',
          'X-Telegram-Init-Data': initData,
          ...init.headers,
        },
      })
    } catch {
      throw new Error(API.includes('127.0.0.1')
        ? 'Не удалось связаться с MacBook. Для доступа с телефона настройте приватный HTTPS-адрес backend через Tailscale.'
        : 'Не удалось связаться с сервисом. Проверьте соединение и попробуйте ещё раз.')
    }
    if (!response.ok) {
      const body = await response.json().catch(() => ({})) as { detail?: string }
      const errorCode = response.headers.get('X-Client-Error-Code') ?? undefined
      const retryAfter = Number(response.headers.get('Retry-After') ?? 0) || undefined
      if (response.status === 429 && errorCode === 'active_jobs') {
        throw new Error('У вас уже есть заявки в обработке. Дождитесь их завершения и попробуйте снова.')
      }
      if (response.status === 429) {
        throw new Error(`Вы отправили несколько заявок подряд. ${retryAfter ? `Подождите около ${retryAfter} сек. ` : 'Подождите немного. '}Попробуйте снова.`)
      }
      if (response.status === 503) {
        throw new Error(`Сейчас очередь занята. ${retryAfter ? `Повторите попытку примерно через ${retryAfter} сек. ` : ''}Попробуйте отправить заявку чуть позже.`)
      }
      const safeMessages: Record<number, string> = {
        401: 'Сеанс Telegram не подтверждён. Закройте приложение и откройте его заново через бота.',
        403: 'У этой учётной записи пока нет доступа к заявкам. Напишите ведущему.',
        404: 'Запись пока недоступна. Обновите список через несколько секунд.',
        409: 'Состояние заявки изменилось. Обновите список и повторите действие.',
        422: body.detail ?? 'Проверьте заполненные поля.',
      }
      throw new Error(safeMessages[response.status] ?? 'Не удалось выполнить действие. Попробуйте позже.')
    }
    return response.status === 204 ? undefined as T : response.json()
  }, [initData])

  const loadRequests = useCallback(async (quiet = false) => {
    if (requestsInFlight.current) return
    requestsInFlight.current = true
    if (!quiet) setIsLoadingRequests(true)
    try {
      const rows = await api<ClientRequest[]>('/requests')
      setRequests(rows)
    } catch (error) {
      if (!quiet) setNotice((error as Error).message)
    } finally {
      requestsInFlight.current = false
      if (!quiet) setIsLoadingRequests(false)
    }
  }, [api])

  const loadMemory = useCallback(async () => {
    setIsLoadingMemory(true)
    try {
      setMemory(await api<MemoryState>('/me/memory'))
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsLoadingMemory(false)
    }
  }, [api])

  useEffect(() => {
    tg?.ready()
    tg?.expand()
  }, [tg])

  useEffect(() => {
    if (hasEmbeddedReading || view !== 'mine' || !initData) return
    let cancelled = false
    const poll = async () => {
      if (cancelled || requestsInFlight.current) return
      await loadRequests(true)
    }
    const timer = window.setInterval(() => { void poll() }, 4000)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [view, initData, loadRequests])

  const visibleSpreads = useMemo(() => {
    const query = search.trim().toLocaleLowerCase('ru')
    return spreads.filter((spread) =>
      !query || `${spread.name_ru} ${spread.category} ${spread.when}`.toLocaleLowerCase('ru').includes(query),
    )
  }, [search])

  const selectedSpread = spreads.find((spread) => spread.id === spreadId)
  const missingTimeframe = mode === 'spread' && Boolean(selectedSpread?.timeframe_required) && !timeframe.trim()

  useLayoutEffect(() => {
    if (!hasOpenedReading || !readingData || skipCardAnimation) return
    const grid = readingCardGridRef.current
    const gridBounds = grid?.getBoundingClientRect()
    const originX = gridBounds ? gridBounds.left + gridBounds.width / 2 : null
    const originY = gridBounds ? gridBounds.top + gridBounds.height / 2 : null
    const cardOrigins: { element: HTMLButtonElement; x: number; y: number; rotation: string; arcX: string; arcY: string }[] = []
    for (let index = 0; index < readingData.positions.length; index += 1) {
      const element = readingCardRefs.current.get(index)
      if (!element) continue
      const bounds = element.getBoundingClientRect()
      cardOrigins.push({
        element,
        x: originX === null ? 0 : originX - (bounds.left + bounds.width / 2),
        y: originY === null ? 0 : originY - (bounds.top + bounds.height / 2),
        rotation: `${(index % 2 === 0 ? -1 : 1) * (7 + index % 4 * 2)}deg`,
        arcX: `${(index % 2 === 0 ? -1 : 1) * (14 + index % 3 * 5)}px`,
        arcY: `${-24 - index % 4 * 7}px`,
      })
    }
    for (const card of cardOrigins) {
      card.element.style.setProperty('--deal-x', `${card.x}px`)
      card.element.style.setProperty('--deal-y', `${card.y}px`)
      card.element.style.setProperty('--deal-rotation', card.rotation)
      card.element.style.setProperty('--deal-arc-x', card.arcX)
      card.element.style.setProperty('--deal-arc-y', card.arcY)
      card.element.dataset.dealReady = 'true'
    }
  }, [hasOpenedReading, readingData, skipCardAnimation])

  useEffect(() => {
    if (!hasOpenedReading || !readingData || selectedRequestId === null) return
    const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)')
    const revealImmediatelyIfNeeded = () => {
      if (!motionPreference.matches) return
      setRevealedCardIndexes(new Set(readingData.positions.map((_, index) => index)))
      setSkipCardAnimation(true)
      revealedReadingIds.current.add(selectedRequestId)
    }
    motionPreference.addEventListener('change', revealImmediatelyIfNeeded)
    return () => motionPreference.removeEventListener('change', revealImmediatelyIfNeeded)
  }, [hasOpenedReading, readingData, selectedRequestId])

  async function submit() {
    if (isSubmitting) return
    if (!apiMode) {
      if (!tg?.sendData) {
        setNotice('Откройте форму из чата с ботом через кнопку «Новый расклад».')
        return
      }
      if (mode === 'question' && !question.trim()) {
        setNotice('Напишите вопрос, чтобы ведущий мог подобрать подходящую схему.')
        return
      }
      if (mode === 'spread' && !spreadId) {
        setNotice('Выберите схему расклада.')
        return
      }
      const selectedSpread = spreads.find((spread) => spread.id === spreadId)
      if (mode === 'spread' && selectedSpread?.timeframe_required && !timeframe.trim()) {
        setNotice('Для этого расклада обязательно укажите срок.')
        return
      }
      try {
        setIsSubmitting(true)
        tg.sendData(JSON.stringify({
          type: 'new_request',
          question: question.trim(),
          topic: topic || null,
          spread_id: mode === 'spread' ? spreadId : null,
          deck: DECK_ID,
          timeframe: mode === 'spread' && timeframe.trim() ? timeframe.trim() : null,
        }))
      } catch {
        setIsSubmitting(false)
        setNotice('Не удалось передать заявку в Telegram. Проверьте соединение и попробуйте ещё раз.')
      }
      return
    }
    if (!initData) {
      setNotice('Откройте приложение через кнопку бота в Telegram, чтобы подтвердить ваш аккаунт.')
      return
    }
    if (mode === 'question' && !question.trim()) {
      setNotice('Напишите вопрос, чтобы ведущий мог подобрать подходящую схему.')
      return
    }
    if (mode === 'spread' && !spreadId) {
      setNotice('Выберите схему расклада.')
      return
    }
    const selectedSpread = spreads.find((spread) => spread.id === spreadId)
    if (mode === 'spread' && selectedSpread?.timeframe_required && !timeframe.trim()) {
      setNotice('Для этого расклада обязательно укажите срок.')
      return
    }
    setIsSubmitting(true)
    setNotice('')
    try {
      const result = await api<CreatedRequest>('/requests', {
        method: 'POST',
        body: JSON.stringify({
          question: question.trim(),
          topic: topic || null,
          spread_id: mode === 'spread' ? spreadId : null,
          deck: DECK_ID,
          timeframe: mode === 'spread' && timeframe.trim() ? timeframe.trim() : null,
        }),
      })
      setQuestion('')
      readingLoadToken.current += 1
      setIsLoadingReading(false)
      setSelectedRequestId(result.id)
      setReadingText('')
      setReadingData(null)
      setHasOpenedReading(false)
      setSkipCardAnimation(false)
      setSelectedCardIndex(null)
      setNotice(result.duplicate
        ? `Заявка №${result.id} уже существует. ${result.status_message}`
        : `Заявка №${result.id} принята. ${result.status_message}`)
      await loadRequests(true)
      setView('mine')
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsSubmitting(false)
    }
  }

  const openReading = useCallback(async (request: ClientRequest) => {
    const loadToken = ++readingLoadToken.current
    const alreadyRevealed = revealedReadingIds.current.has(request.id)
    setSelectedRequestId(request.id)
    setReadingText('')
    setReadingData(null)
    setHasOpenedReading(alreadyRevealed)
    setSkipCardAnimation(alreadyRevealed)
    setSelectedCardIndex(null)
    if (!request.can_view_interpretation) return
    if (embeddedReadingRef.current?.request_id === request.id) {
      setReadingText(embeddedReadingRef.current.text)
      setReadingData(embeddedReadingRef.current)
      setIsLoadingReading(false)
      return
    }
    setIsLoadingReading(true)
    try {
      const result = await api<ReadingData>(`/requests/${request.id}/interpretation`)
      if (loadToken !== readingLoadToken.current) return
      setReadingText(result.text)
      setReadingData(result)
    } catch (error) {
      if (loadToken === readingLoadToken.current) setNotice((error as Error).message)
    } finally {
      if (loadToken === readingLoadToken.current) setIsLoadingReading(false)
    }
  }, [api])

  useEffect(() => {
    if (hasEmbeddedReading) {
      if (embeddedReadingToken && !initialReadingHandled.current) {
        initialReadingHandled.current = true
        setView('mine')
        setIsLoadingReading(true)
        void decodeEmbeddedReading(embeddedReadingToken).then((payload) => {
          embeddedReadingRef.current = payload
          setRequests([{
            id: payload.request_id,
            status_label: 'Расклад готов',
            status_message: 'Готовая трактовка открыта из Telegram.',
            can_view_interpretation: true,
            question: payload.question,
            created_at: new Date().toISOString(),
          }])
          setSelectedRequestId(payload.request_id)
          setReadingText(payload.text)
          setReadingData(payload)
          setHasOpenedReading(false)
          window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}`)
        }).catch((error) => {
          setNotice((error as Error).message)
          setView('new')
        }).finally(() => setIsLoadingReading(false))
      }
      return
    }
    const readingId = Number(new URLSearchParams(window.location.search).get('reading'))
    if (!initData || initialReadingHandled.current || !Number.isSafeInteger(readingId) || readingId < 1) return
    initialReadingHandled.current = true
    setView('mine')
    void loadRequests(true)
    void openReading({ id: readingId, can_view_interpretation: true } as ClientRequest)
  }, [initData, loadRequests, openReading])

  async function toggleMemory() {
    setIsSavingMemory(true)
    try {
      setMemory(await api<MemoryState>('/me/memory', {
        method: 'PUT',
        body: JSON.stringify({ enabled: !memory.enabled }),
      }))
      setNotice(memory.enabled
        ? 'Персональная память выключена. Сохранённые записи не удалены.'
        : 'Персональная память включена для будущих обычных раскладов.')
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsSavingMemory(false)
    }
  }

  async function clearMemory() {
    if (!window.confirm('Очистить сохранённую персональную память? Заявки и отправленные трактовки останутся в истории.')) return
    setIsSavingMemory(true)
    try {
      const result = await api<{ enabled: boolean; items: MemoryState['items'] }>('/me/memory', { method: 'DELETE' })
      setMemory({ enabled: result.enabled, items: result.items })
      setNotice('Персональная память очищена. История заявок не затронута.')
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsSavingMemory(false)
    }
  }

  return (
    <main className="client-shell">
      <header className="client-header">
        <div className="client-brandline"><div className="client-mark">J · A</div><div className="client-kicker">JANE AUSTEN TAROT <span>·</span> PRIVATE READING</div></div>
        <img className="client-deck-art" src="./jat-card-triptych.svg" alt="Три орнаментальные карты Таро в чёрном, золотом и фиолетовом цвете" />
        <h1>Таро Джейн Остин</h1>
        <p className="client-header-caption">Ваш вопрос. Три карты. Новый взгляд.</p>
      </header>

      {apiMode && <nav className="client-nav" aria-label="Разделы приложения">
        <button type="button" className={view === 'new' ? 'active' : ''} aria-current={view === 'new' ? 'page' : undefined} onClick={() => { setView('new'); setNotice('') }}>Новая заявка</button>
        <button type="button" className={view === 'mine' ? 'active' : ''} aria-current={view === 'mine' ? 'page' : undefined} onClick={() => { setView('mine'); setNotice(''); void loadRequests() }}>Мои расклады <span>{requests.length || ''}</span></button>
        <button type="button" className={view === 'memory' ? 'active' : ''} aria-current={view === 'memory' ? 'page' : undefined} onClick={() => { setView('memory'); setNotice(''); void loadMemory() }}>Память</button>
      </nav>}

      {notice && <div className="client-notice" role="status">{notice}<button type="button" aria-label="Скрыть сообщение" onClick={() => setNotice('')}>×</button></div>}

      {view === 'new' && <section className="client-form">
        <div className="client-step"><span>01</span><div><b>С чего начнём?</b><small>Выберите удобный формат</small></div></div>
        <div className="client-mode">
          <button type="button" aria-pressed={mode === 'question'} className={mode === 'question' ? 'selected' : ''} onClick={() => { setMode('question'); setNotice('') }}>
            <span className="mode-icon">✎</span><b>Мой вопрос</b><small>Подберём расклад под ситуацию</small>
          </button>
          <button type="button" aria-pressed={mode === 'spread'} className={mode === 'spread' ? 'selected' : ''} onClick={() => { setMode('spread'); setNotice('') }}>
            <span className="mode-icon">♧</span><b>Готовый расклад</b><small>Выберу схему самостоятельно</small>
          </button>
        </div>

        <div className="client-step"><span>02</span><div><b>{mode === 'question' ? 'О чём вы хотите спросить?' : 'Какую историю исследуем?'}</b><small>Можно написать коротко — важна суть</small></div></div>
        <label className="client-label" htmlFor="question">Ваш вопрос <i>{mode === 'spread' ? 'необязательно' : 'обязательно'}</i></label>
        <textarea id="question" maxLength={500} value={question} onChange={(event) => { setQuestion(event.target.value); setNotice('') }} placeholder="Напишите свой вопрос…" />
        <div className="client-counter">{question.length} / 500</div>

        <label className="client-label" htmlFor="topic">Тема</label>
        <select id="topic" value={topic} onChange={(event) => setTopic(event.target.value)}>
          <option value="">Не указывать</option>
          {topics.map((item) => <option key={item} value={item}>{item[0].toUpperCase() + item.slice(1)}</option>)}
        </select>

        {mode === 'spread' && <>
          <div className="client-step spread-step"><span>03</span><div><b>Выберите схему</b><small>От одной карты до глубокого расклада</small></div></div>
          <input className="spread-search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Найти расклад…" aria-label="Поиск расклада" />
          <div className="client-spreads">
            {visibleSpreads.map((spread) => <button type="button" key={spread.id} aria-pressed={spreadId === spread.id} className={`client-spread ${spreadId === spread.id ? 'selected' : ''}`} onClick={() => { setSpreadId(spread.id); setTimeframe(''); setNotice('') }}>
              <span className="spread-cards">{spread.cards} {spread.cards === 1 ? 'карта' : spread.cards < 5 ? 'карты' : 'карт'}</span>
              <b>{spread.name_ru}</b>
              <small>{spread.when}</small>
              <span className="spread-category">{spread.category}</span>
            </button>)}
          </div>
          {visibleSpreads.length === 0 && <div className="client-empty" role="status">Ничего не найдено. Измените запрос или <button type="button" onClick={() => setSearch('')}>очистите поиск</button>.</div>}
          {spreads.find((spread) => spread.id === spreadId)?.timeframe_required && <>
            <label className="client-label" htmlFor="timeframe">На какой срок? <i>обязательно</i></label>
            <input id="timeframe" className="spread-search" maxLength={120} value={timeframe} onChange={(event) => { setTimeframe(event.target.value); setNotice('') }} placeholder="Например: ближайшая неделя" />
          </>}
        </>}

        <div className="client-memory-note"><b>{apiMode ? `Память ${memory.enabled ? 'включена' : 'выключена'}` : 'Память включена'}</b><small>До пяти последних обычных раскладов. Личные и кризисные заявки не сохраняются. {apiMode ? 'Настройки — в разделе «Память».' : 'Управление — командами /memory и /memory_off в чате с ботом.'}</small></div>
        <button className="client-submit" type="button" onClick={submit} disabled={isSubmitting || (apiMode && !initData) || (!apiMode && !tg?.sendData) || (mode === 'question' && !question.trim()) || (mode === 'spread' && !spreadId) || missingTimeframe} aria-busy={isSubmitting}>
          {isSubmitting ? 'Отправляем заявку…' : 'Отправить заявку'} <span>→</span>
        </button>
        <div className="client-privacy">
          <p>{apiMode ? 'После отправки вы останетесь в приложении: здесь можно следить за статусом и открыть готовую трактовку. Ведущий проверяет её перед отправкой.' : 'После отправки Telegram закроет форму. Бот пришлёт номер заявки и текущий этап; статус можно запросить командой /status. Готовая трактовка придёт в этот чат.'}</p>
          <details className="client-data-note">
            <summary>Как обрабатываются данные</summary>
            <p>Вопрос передаётся из Telegram Mini App на backend: в обычном режиме — через служебное сообщение Telegram боту, а при включённом приватном API — по HTTPS с проверкой Telegram initData. Заявка сохраняется в локальной базе на компьютере ведущего и используется локальной моделью Ollama для подбора схемы и подготовки трактовки. Заявки хранятся в течение срока, заданного настройками сервиса (по умолчанию 180 дней), или до удаления командой /forget. Текст вопроса не включается в краткую персональную память: для обычных заявок в ней могут использоваться только дата, тема, схема, карты, ориентации и ваши оценки. Заявки, отмеченные как личные или кризисные, полностью исключаются из этой памяти. Доступ к заявкам имеют владелец сервиса и администраторы, указанные в настройках. Telegram-уведомления администраторам содержат только номер заявки и отметку о приоритете.</p>
          </details>
        </div>
      </section>}

      {view === 'mine' && <section className="client-form client-history">
        <div className="client-section-heading"><div><span className="client-kicker">YOUR READINGS</span><h2>Мои расклады</h2></div>{!hasEmbeddedReading && <button type="button" className="client-refresh" onClick={() => void loadRequests()} disabled={isLoadingRequests}>{isLoadingRequests ? 'Обновляем…' : 'Обновить'}</button>}</div>
        <p className="client-section-note">{hasEmbeddedReading ? 'Этот расклад открыт из Telegram и доступен без подключения к компьютеру ведущего.' : 'Статусы обновляются автоматически, пока этот раздел открыт.'}</p>
        {isLoadingRequests && requests.length === 0 && <p className="client-empty">Загружаем историю…</p>}
        {!isLoadingRequests && requests.length === 0 && <p className="client-empty">Пока здесь пусто. Первая заявка появится после отправки вопроса.</p>}
        <div className="client-request-list">
          {requests.map((request) => <article className={`client-request ${selectedRequestId === request.id ? 'chosen' : ''}`} key={request.id}>
      <button type="button" className="client-request-main" onClick={() => { readingLoadToken.current += 1; setIsLoadingReading(false); setSelectedRequestId(request.id); setReadingText(''); setReadingData(null); setHasOpenedReading(false); setSkipCardAnimation(false); setRevealedCardIndexes(new Set()); setSelectedCardIndex(null) }} aria-pressed={selectedRequestId === request.id}>
              <span className={`client-status ${statusTone(request.status_label)}`}>{request.status_label}</span>
              <b>{request.question || request.spread_name || 'Готовый расклад'}</b>
              <small>Заявка №{request.id} · {formatDate(request.created_at)}</small>
              <span className="client-request-message">{request.status_message}</span>
            </button>
            {request.can_view_interpretation && <button type="button" className="client-reading-link" onClick={() => void openReading(request)}>{selectedRequestId === request.id && readingText ? 'Обновить текст' : 'Открыть трактовку'} <span>→</span></button>}
            {selectedRequestId === request.id && request.can_view_interpretation && <div className="client-reading">
              {isLoadingReading ? <p className="client-empty">Открываем расклад…</p> : readingData ? <>
                <section className="reading-reveal" aria-label="Раскрытие карт">
                  <span className="client-kicker">YOUR READING</span>
                  <h3>{readingData.spread_name || 'Ваш расклад'}</h3>
                  {readingData.question && <p className="reading-question">{readingData.question}</p>}
                  {!hasOpenedReading ? <>
                    <div className="reading-preview-back" aria-hidden="true"><span>J · A</span><i>✦</i><small>JANE AUSTEN TAROT</small></div>
                    <button type="button" className="reading-open-button" onClick={() => {
                      const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
                      if (reduceMotion) revealedReadingIds.current.add(request.id)
                      setSkipCardAnimation(reduceMotion)
                      setRevealedCardIndexes(reduceMotion
                        ? new Set(readingData.positions.map((_, index) => index))
                        : new Set())
                      setHasOpenedReading(true)
                    }}>Открыть расклад <span>→</span></button>
                  </> : <>
                    <div ref={readingCardGridRef} className={`reading-card-grid ${readingData.spread_name.toLocaleLowerCase('ru').includes('кельтский крест') && readingData.positions.length === 10 ? 'is-celtic-cross' : ''} ${skipCardAnimation ? 'skip-animation' : ''}`}>
                      {readingData.positions.map((card, index) => <button
                        type="button"
                        key={`${card.position_n}-${card.card_id}`}
                        ref={(element) => { if (element) readingCardRefs.current.set(index, element); else readingCardRefs.current.delete(index) }}
                        className={`reading-card ${hasOpenedReading && !skipCardAnimation ? 'is-dealing' : ''} ${card.orientation === 'reversed' ? 'is-reversed' : ''} ${selectedCardIndex === index ? 'is-selected' : ''}`}
                        style={{ '--card-index': index } as React.CSSProperties}
                        disabled={hasOpenedReading && !skipCardAnimation && !revealedCardIndexes.has(index)}
                        aria-expanded={selectedCardIndex === index}
                        aria-controls={selectedCardIndex === index ? 'reading-card-detail' : undefined}
                        aria-label={hasOpenedReading && (skipCardAnimation || revealedCardIndexes.has(index))
                          ? `${card.position_title}: ${card.card_name}, ${card.orientation_label}. ${selectedCardIndex === index ? 'Скрыть описание' : 'Показать описание'}`
                          : `Карта ${index + 1}, ${hasOpenedReading ? 'раскрывается' : 'рубашка вверх'}`}
                        onAnimationEnd={(event) => {
                          if (event.animationName === 'reading-card-flip') {
                            setRevealedCardIndexes((current) => {
                              if (current.has(index)) return current
                              const next = new Set(current)
                              next.add(index)
                              return next
                            })
                            if (index === readingData.positions.length - 1) revealedReadingIds.current.add(request.id)
                          }
                        }}
                        onClick={() => setSelectedCardIndex((current) => current === index ? null : index)}
                      >
                        <span className="reading-card-inner">
                          <span className="reading-card-back" aria-hidden="true"><i>✦</i><b>J · A</b><small>JANE AUSTEN TAROT</small></span>
                          <span className="reading-card-front" aria-hidden={!(hasOpenedReading && (skipCardAnimation || revealedCardIndexes.has(index)))}>
                            <small>{String(card.position_n).padStart(2, '0')} · {card.position_title}</small>
                            <b>{card.card_name}</b>
                            <i>{card.orientation === 'reversed' ? '↶' : '✦'}</i>
                            <span>{card.orientation_label}</span>
                          </span>
                        </span>
                      </button>)}
                    </div>
                    {!skipCardAnimation && <button type="button" className="reading-skip" onClick={() => { revealedReadingIds.current.add(request.id); setRevealedCardIndexes(new Set(readingData.positions.map((_, index) => index))); setSkipCardAnimation(true) }}>Пропустить анимацию</button>}
                    {selectedCardIndex !== null && readingData.positions[selectedCardIndex] && <article id="reading-card-detail" className="reading-card-detail" aria-live="polite">
                      <span className="client-kicker">{readingData.positions[selectedCardIndex].position_title}</span>
                      <h4>{readingData.positions[selectedCardIndex].card_name}</h4>
                      <p className="reading-orientation">{readingData.positions[selectedCardIndex].orientation_label}</p>
                      {readingData.positions[selectedCardIndex].art_line && <p className="reading-art-line">{readingData.positions[selectedCardIndex].art_line}</p>}
                      <p>{readingData.positions[selectedCardIndex].meaning}</p>
                      {readingData.positions[selectedCardIndex].keywords.length > 0 && <div className="reading-keywords">{readingData.positions[selectedCardIndex].keywords.map((word) => <span key={word}>{word}</span>)}</div>}
                    </article>}
                  </>}
                </section>
                {hasOpenedReading && <section className="reading-full-text">
                  <span className="client-kicker">THE INTERPRETATION</span>
                  <h3>История, которую рассказывают карты</h3>
                  <div className="client-reading-text">{renderReadingText(readingText)}</div>
                </section>}
              </> : <p className="client-empty">Не удалось загрузить расклад. Попробуйте открыть его ещё раз.</p>}
            </div>}
          </article>)}
        </div>
        <button type="button" className="client-submit" onClick={() => { setView('new'); setNotice('') }}>Новая заявка <span>→</span></button>
      </section>}

      {view === 'memory' && <section className="client-form client-history">
        <div className="client-section-heading"><div><span className="client-kicker">PERSONAL CONTEXT</span><h2>Персональная память</h2></div></div>
        <p className="client-section-note">В памяти хранятся только дата, тема, схема, карты, ориентации и ваша оценка. Тексты вопросов и трактовок не добавляются.</p>
        <div className="client-memory-state"><span className={`memory-indicator ${memory.enabled ? 'on' : 'off'}`} /> <b>{memory.enabled ? 'Память включена' : 'Память выключена'}</b><small>{memory.enabled ? 'Новые обычные расклады могут дополнять её.' : 'Сохранённые записи остаются, но не передаются модели.'}</small></div>
        <div className="client-memory-actions">
          <button type="button" className="client-refresh" onClick={toggleMemory} disabled={isSavingMemory || isLoadingMemory}>{memory.enabled ? 'Отключить память' : 'Включить память'}</button>
          <button type="button" className="client-clear" onClick={clearMemory} disabled={isSavingMemory || isLoadingMemory || memory.items.length === 0}>Очистить записи</button>
        </div>
        <h3 className="client-subheading">Что сохранено</h3>
        {isLoadingMemory && <p className="client-empty">Загружаем память…</p>}
        {!isLoadingMemory && memory.items.length === 0 && <p className="client-empty">Пока нет сохранённых раскладов.</p>}
        {memory.items.map((item, index) => <article className="client-memory-item" key={`${item.date}-${index}`}>
          <b>{item.spread}</b><small>{item.date} · {item.topic || 'Тема не указана'}</small>
          <p>{item.cards.map((card) => `${card.card_name}${card.orientation === 'reversed' ? ' · перевёрнутая' : ''}`).join(' / ')}</p>
          <small>Ваша оценка: {memoryFeedbackNames[item.feedback] ?? 'не оценено'}</small>
        </article>)}
      </section>}

      <footer className="client-footer">JANE AUSTEN TAROT <span>·</span> A PRIVATE LITTLE RITUAL</footer>
    </main>
  )
}
