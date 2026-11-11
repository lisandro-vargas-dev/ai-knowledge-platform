import { useState } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { AUTH_TOKEN_STORAGE_KEY, AUTH_UNAUTHORIZED_EVENT, ApiError } from '../api/client';
import { AuthModal } from '../components/Auth/AuthModal';
import { Header } from '../components/Header';
import { AuthProvider } from '../context/AuthContext';
import { useAuth } from '../context/useAuth';
import * as authApi from '../services/authApi';

vi.mock('../services/authApi', () => ({
  login: vi.fn(),
  register: vi.fn(),
  getCurrentUser: vi.fn(),
}));

function AuthHarness() {
  const { sessionExpiredMessage, clearSessionExpiredMessage } = useAuth();
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <Header
        healthStatus="online"
        onRefreshHealth={vi.fn()}
        activeModel="gpt-4o-mini"
        totalTokensUsed={0}
        isSettingsOpen={false}
        onToggleSettings={vi.fn()}
        onClearChat={vi.fn()}
        hasMessages={false}
        onOpenAuthModal={() => setIsOpen(true)}
      />
      <AuthModal
        isOpen={isOpen || Boolean(sessionExpiredMessage)}
        onClose={() => {
          setIsOpen(false);
          clearSessionExpiredMessage();
        }}
      />
    </>
  );
}

describe('AuthModal & AuthContext UI', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    window.localStorage.clear();
  });

  it('switches tabs, validates email/password, and renders error banner on invalid credentials', async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(authApi.login).mockRejectedValueOnce(
      new ApiError(401, 'Invalid email or password.', 'Invalid email or password.', false),
    );

    render(
      <AuthProvider>
        <AuthHarness />
      </AuthProvider>,
    );

    await user.click(screen.getByTestId('signin-button'));
    expect(screen.getByTestId('auth-modal')).toBeInTheDocument();

    const emailInput = screen.getByLabelText(/^email$/i);
    const passwordInput = screen.getByLabelText(/^password$/i);
    const submitBtn = screen.getByTestId('auth-submit-button');

    // Invalid email validation
    await user.type(emailInput, 'not-valid');
    await user.type(passwordInput, '123456');
    await user.click(submitBtn);
    expect(screen.getByTestId('auth-error-banner')).toHaveTextContent(
      /valid email address/i,
    );
    expect(authApi.login).not.toHaveBeenCalled();

    // Switch to Create Account tab -> short password validation
    await user.click(screen.getByTestId('auth-tab-register'));
    expect(screen.getByTestId('auth-tab-register')).toHaveAttribute('aria-selected', 'true');
    await user.clear(emailInput);
    await user.type(emailInput, 'user@example.com');
    await user.clear(passwordInput);
    await user.type(passwordInput, '123');
    await user.click(submitBtn);
    expect(screen.getByTestId('auth-error-banner')).toHaveTextContent(
      /at least 6 characters/i,
    );
    expect(authApi.register).not.toHaveBeenCalled();

    // Switch back to Sign In and trigger backend 401 error banner
    await user.click(screen.getByTestId('auth-tab-login'));
    await user.clear(passwordInput);
    await user.type(passwordInput, 'wrongpass');
    await user.click(submitBtn);

    await waitFor(() => {
      expect(screen.getByTestId('auth-error-banner')).toHaveTextContent(
        /invalid email or password/i,
      );
    });
  });

  it('signs in, shows user email in Header, stores JWT, and supports Logout', async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(authApi.login).mockResolvedValueOnce({
      access_token: 'jwt-alice-token',
      token_type: 'bearer',
      user: {
        id: 'u-alice',
        email: 'alice@example.com',
        role: 'user',
        is_active: true,
        created_at: '2026-11-11T10:00:00Z',
      },
    });

    render(
      <AuthProvider>
        <AuthHarness />
      </AuthProvider>,
    );

    expect(screen.getByTestId('signin-button')).toBeInTheDocument();
    await user.click(screen.getByTestId('signin-button'));

    await user.type(screen.getByLabelText(/^email$/i), 'alice@example.com');
    await user.type(screen.getByLabelText(/^password$/i), 'Secret123!');
    await user.click(screen.getByTestId('auth-submit-button'));

    await waitFor(() => {
      expect(screen.queryByTestId('auth-modal')).not.toBeInTheDocument();
    });

    expect(window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY)).toBe('jwt-alice-token');
    expect(screen.getByTestId('header-user-email')).toHaveTextContent('alice@example.com');
    expect(screen.getByTestId('logout-button')).toBeInTheDocument();

    // Logout clears state and localStorage
    await user.click(screen.getByTestId('logout-button'));
    expect(window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY)).toBeNull();
    expect(screen.getByTestId('signin-button')).toBeInTheDocument();
  });

  it('creates an account, signs in automatically, and handles session expiry event', async () => {
    const user = userEvent.setup({ delay: null });
    const newUser = {
      id: 'u-bob',
      email: 'bob@example.com',
      role: 'user',
      is_active: true,
      created_at: '2026-11-11T10:00:00Z',
    };
    vi.mocked(authApi.register).mockResolvedValueOnce(newUser);
    vi.mocked(authApi.login).mockResolvedValueOnce({
      access_token: 'jwt-bob-token',
      token_type: 'bearer',
      user: newUser,
    });

    render(
      <AuthProvider>
        <AuthHarness />
      </AuthProvider>,
    );

    await user.click(screen.getByTestId('signin-button'));
    await user.click(screen.getByTestId('auth-tab-register'));
    await user.type(screen.getByLabelText(/^email$/i), 'bob@example.com');
    await user.type(screen.getByLabelText(/^password$/i), 'StrongPass123!');
    await user.click(screen.getByTestId('auth-submit-button'));

    await waitFor(() => {
      expect(screen.getByTestId('header-user-email')).toHaveTextContent('bob@example.com');
    });
    expect(authApi.register).toHaveBeenCalledWith({
      email: 'bob@example.com',
      password: 'StrongPass123!',
    });

    // Simulate 401 broadcast from apiFetch
    act(() => {
      window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT));
    });

    await waitFor(() => {
      expect(screen.getByTestId('auth-modal')).toBeInTheDocument();
    });
    expect(screen.getByTestId('session-expired-banner')).toHaveTextContent(/session has expired/i);
    expect(screen.getByTestId('signin-button')).toBeInTheDocument();
  });
});
