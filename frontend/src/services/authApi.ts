import {
  ApiError,
  type ApiFetchOptions,
  apiFetch,
  parseErrorResponse,
} from '../api/client';
import type {
  AuthResponse,
  LoginCredentials,
  RegisterData,
  User,
} from '../types/auth';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

async function authRequest<T>(path: string, options?: ApiFetchOptions): Promise<T> {
  let response: Response;
  try {
    response = await apiFetch(`${API_BASE_URL}${path}`, options);
  } catch (err) {
    throw new ApiError(
      0,
      'Failed to connect to backend service',
      err instanceof Error ? err.message : String(err),
      true,
    );
  }

  if (!response.ok) {
    let data: unknown;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    throw parseErrorResponse(response.status, data);
  }

  return (await response.json()) as T;
}

export async function login(credentials: LoginCredentials): Promise<AuthResponse> {
  return authRequest<AuthResponse>('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(credentials),
    skipAuth: true,
    skipUnauthorizedBroadcast: true,
  });
}

export async function register(data: RegisterData): Promise<User> {
  return authRequest<User>('/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    skipAuth: true,
    skipUnauthorizedBroadcast: true,
  });
}

export async function getCurrentUser(tokenOverride?: string): Promise<User> {
  if (tokenOverride) {
    return authRequest<User>('/auth/me', {
      headers: { Authorization: `Bearer ${tokenOverride}` },
      skipAuth: true,
    });
  }
  return authRequest<User>('/auth/me');
}
