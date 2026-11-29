import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { I18nProvider } from '../i18n';
import { ServerPanel } from './ServerPanel';

const tail = `lm-serve exited before becoming healthy:\n${'token dump\n'.repeat(30)}`;

/** The start request, not the API-key status read that the panel also makes. */
function serveBody(fetchMock: { mock: { calls: unknown[][] } }) {
  const posted = fetchMock.mock.calls.find((call) => String((call[1] as RequestInit | undefined)?.body ?? '').includes('"model"'));
  if (!posted) throw new Error('no serve request');
  return JSON.parse(String((posted[1] as RequestInit).body));
}

describe('ServerPanel', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input) === '/control/api') {
          return new Response(JSON.stringify({ configured: false, provider: '' }), { status: 200, headers: { 'Content-Type': 'application/json' } });
        }
        return new Response('{}', { status: 404, headers: { 'Content-Type': 'application/json' } });
      }),
    );
  });

  it('offers the API key fields above the model list', async () => {
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('heading', { name: 'API models' })).toBeTruthy();
    expect(await screen.findByLabelText('Provider')).toBeTruthy();
    expect(screen.getByLabelText('API key')).toBeTruthy();
  });

  it('announces a short failure and keeps the log tail out of the alert', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input) === '/control/api') {
          return new Response(JSON.stringify({ configured: false, provider: '' }), { status: 200, headers: { 'Content-Type': 'application/json' } });
        }
        return new Response(JSON.stringify({ ok: false, error: tail }), { status: 502, headers: { 'Content-Type': 'application/json' } });
      }),
    );
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} onStarted={() => {}} />
      </I18nProvider>,
    );
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: /^Start Qwen3\.5-4B(?! Uncensored)/ }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toBe('Could not start the model on the server.');
    expect(alert.textContent).not.toContain('token dump');
    expect(screen.getByText(/token dump/)).toBeTruthy();
  });


  it('marks serve buttons that read images with a vision icon', () => {
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(document.querySelectorAll('.serve-model-groups .model-vision')).toHaveLength(9);
  });

  it('hides the eye on the running model when the server reports vision unavailable', () => {
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} runningModel="qwen3.5-4b" runningVision="unavailable" onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('button', { name: /^Start Qwen3\.5-4B(?! Uncensored)/ }).querySelector('.model-vision')).toBeNull();
    expect(document.querySelectorAll('.serve-model-groups .model-vision')).toHaveLength(8);
  });

  it('groups serve buttons under stock and uncensored headings', () => {
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByText('Stock models')).toBeTruthy();
    expect(screen.getByText('Uncensored')).toBeTruthy();
    const groups = document.querySelectorAll('.serve-model-groups .model-picker-group');
    expect(groups).toHaveLength(2);
    expect(groups[0]?.querySelectorAll('.serve-actions button')).toHaveLength(8);
    expect(groups[1]?.querySelectorAll('.serve-actions button')).toHaveLength(7);
  });

  it('offers the uncensored Qwen and marks only the matching button as running', () => {
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} runningModel="qwen3.5-4b-uncensored" onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('button', { name: /Start Qwen3\.5-4B Uncensored/ }).getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: /^Start Qwen3\.5-4B(?! Uncensored)/ }).getAttribute('aria-pressed')).toBe('false');
    expect(screen.getByRole('button', { name: /^Start Gemma 4 E4B(?! Uncensored)/ }).getAttribute('aria-pressed')).toBe('false');
  });

  it('keeps plain Qwen pressed for the plain model name', () => {
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} runningModel="qwen3.5-4b" onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('button', { name: /^Start Qwen3\.5-4B(?! Uncensored)/ }).getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: /Start Qwen3\.5-4B Uncensored/ }).getAttribute('aria-pressed')).toBe('false');
  });

  it('sends --id qwen-uncensored when its button is confirmed', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200, headers: { 'Content-Type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} onStarted={() => {}} />
      </I18nProvider>,
    );
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: /Start Qwen3\.5-4B Uncensored/ }));
    expect(confirm).toHaveBeenCalledWith('Stop the current model and start Qwen3.5-4B Uncensored?');
    await screen.findByRole('status');
    const body = serveBody(fetchMock);
    expect(body.model).toBe('qwen-uncensored');
  });

  it('sends --id gemma-uncensored and marks only it running by its llama-server alias', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200, headers: { 'Content-Type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} runningModel="gemma-4-e4b-uncensored" onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('button', { name: /Start Gemma 4 E4B Uncensored/ }).getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: /^Start Gemma 4 E4B(?! Uncensored)/ }).getAttribute('aria-pressed')).toBe('false');
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: /Start Gemma 4 E4B Uncensored/ }));
    await screen.findByRole('status');
    const body = serveBody(fetchMock);
    expect(body.model).toBe('gemma-uncensored');
  });

  it('sends --id whiterabbitneo and marks it running by its llama-server alias', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200, headers: { 'Content-Type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    render(
      <I18nProvider locale="en">
        <ServerPanel busy={false} runningModel="whiterabbitneo-2.5-7b" onStarted={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('button', { name: 'Start WhiteRabbitNeo 2.5 7B' }).getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: /^Start Qwen3\.5-4B(?! Uncensored)/ }).getAttribute('aria-pressed')).toBe('false');
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: 'Start WhiteRabbitNeo 2.5 7B' }));
    await screen.findByRole('status');
    const body = serveBody(fetchMock);
    expect(body.model).toBe('whiterabbitneo');
  });
});
