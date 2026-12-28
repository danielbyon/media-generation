export type Project = {
  project_id: string;
  name: string;
  created_at: string;
};

export type SessionResponse = {
  authenticated: boolean;
  csrf_token?: string;
  expires_at?: string;
};

/** Keep API calls on the app origin and include its session cookie. */
export function apiFetch(input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  return fetch(input, { ...init, credentials: "same-origin" });
}

/** Turn the server's JSON error response into the message shown by the UI. */
export async function responseError(response: Response): Promise<Error> {
  const body = (await response.json().catch(() => null)) as
    | { detail?: string }
    | null;
  return new Error(body?.detail ?? `Request failed (${response.status})`);
}
