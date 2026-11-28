import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { I18nProvider } from '../i18n';
import { ApiKeyControl, pageHostIsLoopback } from './ApiKeyControl';

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

describe('ApiKeyControl', () => {
  it('sends the chosen provider and key, then clears the field', async () => {
    const bodies: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === '/control/api' && (!init?.method || init.method === 'GET')) return json({ configured: false, provider: '' });
        if (url === '/control/api' && init?.method === 'POST') {
          bodies.push(String(init.body));
          return json({ configured: true, provider: 'openai' });
        }
        return json({ error: { message: 'no', code: 'nope' } }, 500);
      }),
    );
    const onSaved = vi.fn();
    render(
      <I18nProvider locale="en">
        <ApiKeyControl onSaved={onSaved} onCleared={() => {}} />
      </I18nProvider>,
    );
    await screen.findByText('No API key is set.');
    const providerSelect = screen.getByLabelText('Provider') as HTMLSelectElement;
    expect(
      [...providerSelect.options]
        .filter((option) => option.value === 'anthropic' || option.value === 'xai' || option.value === 'gemini')
        .map((option) => `${option.value}:${option.textContent}`),
    ).toEqual(['anthropic:Anthropic', 'xai:xAI', 'gemini:Google Gemini']);
    fireEvent.change(providerSelect, { target: { value: 'openai' } });
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret-from-the-page' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }));
    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
    expect(JSON.parse(bodies[0] ?? '{}')).toEqual({ provider: 'openai', key: 'secret-from-the-page', base: '' });
    expect((screen.getByLabelText('API key') as HTMLInputElement).value).toBe('');
    expect(screen.getByText('Key saved.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Remove the key set from this page' })).toBeTruthy();
  });

  it('refuses a custom address that is not https before sending it', async () => {
    const fetch = vi.fn(async () => json({ configured: false, provider: '' }));
    vi.stubGlobal('fetch', fetch);
    render(
      <I18nProvider locale="en">
        <ApiKeyControl onSaved={() => {}} onCleared={() => {}} />
      </I18nProvider>,
    );
    await screen.findByText('No API key is set.');
    fireEvent.change(screen.getByLabelText('Provider'), { target: { value: 'custom' } });
    fireEvent.change(screen.getByLabelText('API address'), { target: { value: 'http://203.0.113.9/v1' } });
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'k' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }));
    expect((await screen.findByRole('alert')).textContent).toBe('Enter an https address, or http on this machine.');
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('removing the key reloads models and does not turn the internet on', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        if (String(input) === '/control/api' && (!init?.method || init.method === 'GET')) {
          return json({ configured: true, provider: 'openai' });
        }
        if (String(input) === '/control/api' && init?.method === 'POST') return json({ configured: false, provider: '' });
        return json({ error: { message: 'no', code: 'nope' } }, 500);
      }),
    );
    const onSaved = vi.fn();
    const onCleared = vi.fn();
    render(
      <I18nProvider locale="en">
        <ApiKeyControl onSaved={onSaved} onCleared={onCleared} />
      </I18nProvider>,
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Remove the key set from this page' }));
    await waitFor(() => expect(onCleared).toHaveBeenCalledTimes(1));
    expect(onSaved).not.toHaveBeenCalled();
    expect(screen.getByText(/Key removed\./)).toBeTruthy();
  });

  it('treats only this machine as a place that may send a key', () => {
    expect(pageHostIsLoopback('localhost')).toBe(true);
    expect(pageHostIsLoopback('127.0.0.1')).toBe(true);
    expect(pageHostIsLoopback('::1')).toBe(true);
    expect(pageHostIsLoopback('[::1]')).toBe(true);
    expect(pageHostIsLoopback('192.0.2.10')).toBe(false);
  });

  it('does not post a key when the page was opened over the LAN', async () => {
    const fetch = vi.fn(async () => json({ configured: false, provider: '' }));
    vi.stubGlobal('fetch', fetch);
    const realLocation = window.location;
    Object.defineProperty(window, 'location', { configurable: true, value: { ...realLocation, hostname: '192.0.2.10' } });
    try {
      render(
        <I18nProvider locale="en">
          <ApiKeyControl onSaved={() => {}} onCleared={() => {}} />
        </I18nProvider>,
      );
      await screen.findByText('No API key is set.');
      fireEvent.change(screen.getByLabelText('Provider'), { target: { value: 'openai' } });
      fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret-from-the-page' } });
      fireEvent.click(screen.getByRole('button', { name: 'Save key' }));
      expect((await screen.findByRole('alert')).textContent).toBe(
        'Set the API key in the server environment. This page can set one only on this machine.',
      );
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(JSON.stringify(fetch.mock.calls)).not.toContain('secret-from-the-page');
    } finally {
      Object.defineProperty(window, 'location', { configurable: true, value: realLocation });
    }
  });
});
