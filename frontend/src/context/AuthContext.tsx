import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AUTH_UNAUTHORIZED_EVENT,
  ApiError,
  clearStoredToken,
  getStoredToken,
  setStoredToken,
} from '../api/client';
import * as authApi from '../services/authApi';
import type { LoginCredentials, RegisterData, User } from '../types/auth';
import { AuthContext, type AuthContextValue } from './useAuth';

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() => getStoredToken());
  const [user, setUser] = useState<User | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(() => Boolean(getStoredToken()));
  const [sessionExpiredMessage, setSessionExpiredMessage] = useState<string | null>(null);

  useEffect(() => {
    const initialToken = getStoredToken();
    if (!initialToken) {
      return;
    }

    let active = true;
    void authApi
      .getCurrentUser(initialToken)
      .then((currentUser) => {
        if (!active) {
          return;
        }
        setToken(initialToken);
        setUser(currentUser);
      })
      .catch((err) => {
        if (!active) {
          return;
        }
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          clearStoredToken();
          setToken(null);
          setUser(null);
        }
      })
      .finally(() => {
        if (active) {
          setIsLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const handleUnauthorized = (event: Event) => {
      const detailMessage = (event as CustomEvent<{ message?: string }> | undefined)?.detail
        ?.message;
      clearStoredToken();
      setToken(null);
      setUser(null);
      setIsLoading(false);
      setSessionExpiredMessage(
        detailMessage && detailMessage.trim()
          ? detailMessage
          : 'Your session has expired. Please sign in again.',
      );
    };

    window.addEventListener(AUTH_UNAUTHORIZED_EVENT, handleUnauthorized);
    return () => {
      window.removeEventListener(AUTH_UNAUTHORIZED_EVENT, handleUnauthorized);
    };
  }, []);

  const login = useCallback(async (credentials: LoginCredentials): Promise<User> => {
    const authRes = await authApi.login(credentials);
    setStoredToken(authRes.access_token);
    setToken(authRes.access_token);
    setUser(authRes.user);
    setSessionExpiredMessage(null);
    return authRes.user;
  }, []);

  const register = useCallback(async (data: RegisterData): Promise<User> => {
    await authApi.register(data);
    const authRes = await authApi.login(data);
    setStoredToken(authRes.access_token);
    setToken(authRes.access_token);
    setUser(authRes.user);
    setSessionExpiredMessage(null);
    return authRes.user;
  }, []);

  const logout = useCallback(() => {
    clearStoredToken();
    setToken(null);
    setUser(null);
    setSessionExpiredMessage(null);
  }, []);

  const clearSessionExpiredMessage = useCallback(() => {
    setSessionExpiredMessage(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      token,
      isAuthenticated: Boolean(user && token),
      isLoading,
      sessionExpiredMessage,
      login,
      register,
      logout,
      clearSessionExpiredMessage,
    }),
    [
      user,
      token,
      isLoading,
      sessionExpiredMessage,
      login,
      register,
      logout,
      clearSessionExpiredMessage,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};
