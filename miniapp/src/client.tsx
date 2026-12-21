import React from 'react'
import ReactDOM from 'react-dom/client'
import ClientApp from './ClientApp'
import './client.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ClientApp />
  </React.StrictMode>,
)
