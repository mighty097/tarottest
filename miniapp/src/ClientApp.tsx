import { useEffect, useState } from 'react'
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

const DECK_ID = 'jane_austen'
const spreads = spreadsRaw.trim().split('\n').map((line) => JSON.parse(line) as Spread).filter((spread) => spread.selectable !== false)

const topics = ['отношения', 'работа', 'деньги', 'самопознание', 'другое']

export default function ClientApp() {
  const tg = window.Telegram?.WebApp
  const [mode, setMode] = useState<'question' | 'spread'>('question')
  const [question, setQuestion] = useState('')
  const [topic, setTopic] = useState('')
  const [spreadId, setSpreadId] = useState(spreads[0]?.id ?? '')
  const [timeframe, setTimeframe] = useState('')
  const [search, setSearch] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    tg?.ready()
    tg?.expand()
  }, [tg])

  const visibleSpreads = spreads.filter((spread) => {
    const query = search.trim().toLocaleLowerCase('ru')
    return (
      !query ||
      `${spread.name_ru} ${spread.category} ${spread.when}`
        .toLocaleLowerCase('ru')
        .includes(query)
    )
  })

  function submit() {
    if (!tg) {
      setNotice('Откройте эту форму из Telegram через кнопку бота.')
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
    tg.sendData(JSON.stringify({
      type: 'new_request',
      question: question.trim(),
      topic: topic || null,
      spread_id: mode === 'spread' ? spreadId : null,
      deck: DECK_ID,
      timeframe: mode === 'spread' && timeframe.trim() ? timeframe.trim() : null,
    }))
  }

  return (
    <main className="client-shell">
      <header className="client-header">
        <div className="client-mark">J · A</div>
        <div className="client-kicker">JANE AUSTEN TAROT · PRIVATE READING</div>
        <h1>История начинается<br /><em>с вопроса.</em></h1>
        <p>Спокойно сформулируйте то, что сейчас занимает ваши мысли. Ведущий внимательно прочитает заявку и подготовит расклад.</p>
        <div className="client-rule"><span>✦</span></div>
      </header>

      <section className="client-form">
        <div className="client-step"><span>01</span><div><b>С чего начнём?</b><small>Выберите удобный формат</small></div></div>
        <div className="client-mode">
          <button className={mode === 'question' ? 'selected' : ''} onClick={() => { setMode('question'); setNotice('') }}>
            <span className="mode-icon">✎</span><b>Мой вопрос</b><small>Подберём расклад под ситуацию</small>
          </button>
          <button className={mode === 'spread' ? 'selected' : ''} onClick={() => { setMode('spread'); setNotice('') }}>
            <span className="mode-icon">♧</span><b>Готовый расклад</b><small>Выберу схему самостоятельно</small>
          </button>
        </div>

        <div className="client-step"><span>02</span><div><b>{mode === 'question' ? 'О чём вы хотите спросить?' : 'Какую историю исследуем?'}</b><small>Можно написать коротко — важна суть</small></div></div>
        <label className="client-label" htmlFor="question">Ваш вопрос <i>необязательно для готовой схемы</i></label>
        <textarea id="question" maxLength={500} value={question} onChange={(event) => { setQuestion(event.target.value); setNotice('') }} placeholder="Например: на что мне стоит обратить внимание в ближайшее время?" />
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
            {visibleSpreads.map((spread) => <button key={spread.id} className={`client-spread ${spreadId === spread.id ? 'selected' : ''}`} onClick={() => { setSpreadId(spread.id); setNotice('') }}>
              <span className="spread-cards">{spread.cards} {spread.cards === 1 ? 'карта' : spread.cards < 5 ? 'карты' : 'карт'}</span>
              <b>{spread.name_ru}</b>
              <small>{spread.when}</small>
              <span className="spread-category">{spread.category}</span>
            </button>)}
          </div>
          {spreads.find((spread) => spread.id === spreadId)?.timeframe_required && <>
            <label className="client-label" htmlFor="timeframe">На какой срок? <i>обязательно</i></label>
            <input id="timeframe" className="spread-search" maxLength={120} value={timeframe} onChange={(event) => { setTimeframe(event.target.value); setNotice('') }} placeholder="Например: сегодня, ближайшая неделя, 1–15 января" />
          </>}
        </>}

        {notice && <div className="client-notice" role="status">{notice}</div>}
        <div className="client-memory"><span><b>Персональная память включена по умолчанию</b><small>В будущих трактовках учитываются до пяти последних раскладов и ваши оценки. Вопросы и тексты трактовок не передаются в контекст модели. Отключить память можно командой /memory_off, посмотреть сохранённое — /memory.</small></span></div>
        <button className="client-submit" onClick={submit}>Отправить заявку <span>→</span></button>
        <p className="client-privacy">Заявка поступит ведущему в закрытый рабочий чат. Расклад — повод для размышления, а не гарантированный прогноз.</p>
      </section>
      <footer className="client-footer">JANE AUSTEN TAROT <span>·</span> A PRIVATE LITTLE RITUAL</footer>
    </main>
  )
}
