import { useEffect, useId, useState } from 'react';
import { useI18n } from '../i18n';
import { ApiError, fetchApiKeyStatus, saveApiKey, type ApiKeyStatus } from '../lib/api';
import { errorText } from './MessageView';

const PROVIDERS = ['openai', 'anthropic', 'xai', 'gemini', 'mistral', 'groq', 'deepseek', 'openrouter', 'custom'] as const;
type ProviderId = (typeof PROVIDERS)[number];

function isProvider(value: string): value is ProviderId {
  return (PROVIDERS as readonly string[]).includes(value);
}

/** True for a page opened on this machine. A LAN hostname must not be sent a key. */
export function pageHostIsLoopback(hostname: string): boolean {
  const host = hostname.replace(/^\[|\]$/g, '');
  return host === '127.0.0.1' || host === 'localhost' || host === '::1';
}

/** https anywhere, or http on loopback. The address is the user's, not one named in this file. */
function usableBase(base: string): boolean {
  try {
    const url = new URL(base);
    const host = url.hostname.replace(/^\[|\]$/g, '');
    const loopback = host === '127.0.0.1' || host === 'localhost' || host === '::1';
    return (url.protocol === 'https:' && host !== '') || (url.protocol === 'http:' && loopback);
  } catch {
    return false;
  }
}

/** Settings control that sends an API key to this server. The key is kept in component state only
 * until the request, then cleared. It is not written to the conversation store. */
export function ApiKeyControl({ onSaved, onCleared }: { onSaved: () => void; onCleared: () => void }) {
  const { t } = useI18n();
  const id = useId();
  const [status, setStatus] = useState<ApiKeyStatus | null>(null);
  const [missing, setMissing] = useState(false);
  const [provider, setProvider] = useState('');
  const [secret, setSecret] = useState('');
  const [base, setBase] = useState('');
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchApiKeyStatus(controller.signal).then(
      (next) => {
        setStatus(next);
        if (isProvider(next.provider)) setProvider(next.provider);
      },
      (e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        if (e instanceof ApiError && (e.status === 404 || e.status === 405)) setMissing(true);
        else setError(e instanceof ApiError ? errorText(t, e) : t('error.network'));
      },
    );
    return () => controller.abort();
  }, [t]);

  const providerName = (value: string) => (isProvider(value) ? t(`apiKey.${value}`) : value);

  const save = async () => {
    setError(null);
    setNote(null);
    if (!pageHostIsLoopback(window.location.hostname)) {
      setError(t('error.key_local_only'));
      return;
    }
    if (!isProvider(provider)) return;
    if (!secret) {
      setError(t('apiKey.needKey'));
      return;
    }
    if (provider === 'custom' && !usableBase(base.trim())) {
      setError(t('apiKey.needBase'));
      return;
    }
    setBusy(true);
    try {
      const next = await saveApiKey({
        provider,
        key: secret,
        base: provider === 'custom' ? base.trim() : '',
      });
      setSecret('');
      setStatus(next);
      setNote(t('apiKey.saved'));
      onSaved();
    } catch (e) {
      setError(e instanceof ApiError ? errorText(t, e) : t('error.network'));
    } finally {
      setBusy(false);
    }
  };

  const remove = async () => {
    setError(null);
    setNote(null);
    if (!pageHostIsLoopback(window.location.hostname)) {
      setError(t('error.key_local_only'));
      return;
    }
    setBusy(true);
    try {
      const next = await saveApiKey({ provider: '', key: '' });
      setSecret('');
      setProvider(isProvider(next.provider) ? next.provider : '');
      setStatus(next);
      setNote(t('apiKey.removed'));
      onCleared();
    } catch (e) {
      setError(e instanceof ApiError ? errorText(t, e) : t('error.network'));
    } finally {
      setBusy(false);
    }
  };

  const pageKey = status?.configured === true && status.provider !== 'env' && status.provider !== '';

  return (
    <div className="field field-wide">
      <h3 id={`${id}-h`}>{t('apiKey.title')}</h3>
      <p className="hint">{t('apiKey.hint')}</p>
      {missing ? (
        <p className="hint" role="status">
          {t('apiKey.unavailable')}
        </p>
      ) : (
        <>
          <label htmlFor={`${id}-provider`}>{t('apiKey.provider')}</label>
          <select
            id={`${id}-provider`}
            value={provider}
            disabled={busy}
            onChange={(e) => {
              setProvider(e.target.value);
              setNote(null);
            }}
          >
            <option value="">{t('apiKey.choose')}</option>
            {PROVIDERS.map((name) => (
              <option key={name} value={name}>
                {t(`apiKey.${name}`)}
              </option>
            ))}
          </select>
          {provider === 'custom' && (
            <>
              <label htmlFor={`${id}-base`}>{t('apiKey.base')}</label>
              <input
                id={`${id}-base`}
                type="url"
                value={base}
                disabled={busy}
                autoComplete="off"
                spellCheck={false}
                aria-describedby={`${id}-base-hint`}
                onChange={(e) => setBase(e.target.value)}
              />
              <p id={`${id}-base-hint`} className="hint">
                {t('apiKey.baseHint')}
              </p>
            </>
          )}
          <label htmlFor={`${id}-key`}>{t('apiKey.key')}</label>
          <input
            id={`${id}-key`}
            type="password"
            value={secret}
            disabled={busy || provider === ''}
            autoComplete="off"
            spellCheck={false}
            onChange={(e) => setSecret(e.target.value)}
          />
          <div>
            <button type="button" disabled={busy || provider === '' || secret === ''} onClick={() => void save()}>
              {t('apiKey.save')}
            </button>
            {pageKey && (
              <>
                {' '}
                <button type="button" disabled={busy} onClick={() => void remove()}>
                  {t('apiKey.remove')}
                </button>
              </>
            )}
          </div>
          <p role="status">
            {note}
            {!note && status?.provider === 'env' && status.configured && t('apiKey.setEnv')}
            {!note && pageKey && t('apiKey.set', { name: providerName(status?.provider ?? '') })}
            {!note && status && !status.configured && t('apiKey.none')}
          </p>
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
        </>
      )}
    </div>
  );
}
