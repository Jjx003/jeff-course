import { fail, redirect } from '@sveltejs/kit';
import type { Actions, PageServerLoad } from './$types';
import { createUser, listUsers, profileError } from '$lib/server/auth.js';

export const load: PageServerLoad = async ({ locals, url }) => {
  return {
    users: await listUsers(),
    currentUserId: locals.user?.id ?? null,
    created: url.searchParams.get('created')
  };
};

export const actions: Actions = {
  create: async ({ request }) => {
    const form = await request.formData();
    const name = String(form.get('name') ?? '');
    let created;
    try {
      created = await createUser({ name, role: 'learner' });
    } catch (err) {
      return fail(400, { name, error: profileError(err) });
    }
    // Redirect so a refresh doesn't re-post the form.
    throw redirect(303, `/auth/users?created=${encodeURIComponent(created.name)}`);
  }
};
