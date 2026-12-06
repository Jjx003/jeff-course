import { fail, redirect } from '@sveltejs/kit';
import type { Actions, PageServerLoad } from './$types';
import { createSession, createUser, getUserById, listUsers, profileError } from '$lib/server/auth.js';

export const load: PageServerLoad = async ({ locals, url }) => {
  if (!locals.hasUsers) throw redirect(303, '/auth/setup');
  return {
    next: url.searchParams.get('next') ?? '/tracks',
    users: await listUsers(),
    currentUserId: locals.user?.id ?? null
  };
};

export const actions: Actions = {
  default: async ({ cookies, request, url }) => {
    const form = await request.formData();
    const next = url.searchParams.get('next') ?? '/tracks';
    const target = next.startsWith('/') ? next : '/tracks';

    // "New here?" on the picker: a signed-out visitor can't reach /auth/users,
    // so the picker itself creates the profile and signs them in. Profiles are
    // passwordless by design (trusted LAN), the same trust the picker grants.
    const newName = form.get('name');
    if (newName !== null) {
      const name = String(newName);
      try {
        const created = await createUser({ name, role: 'learner' });
        await createSession(cookies, created.id);
      } catch (err) {
        return fail(400, { name, error: profileError(err) });
      }
      throw redirect(303, target);
    }

    const userId = String(form.get('userId') ?? '');
    const user = await getUserById(userId);
    if (!user) {
      return fail(400, { error: 'That profile is no longer available.' });
    }
    await createSession(cookies, user.id);
    throw redirect(303, target);
  }
};
