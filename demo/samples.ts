// SPDX-License-Identifier: Apache-2.0
// Representative output text for the recorded race stage, one sample per receipt prompt.
// These are written for this page so the timing has something readable to carry. They are not the
// recorded model output (the receipts store token counts and timings, not text). splitTokens cuts each
// sample into exactly the recorded token count, so the lanes finish on the receipt's numbers.

export const SAMPLES: Record<string, string> = {
  json_autofill: `{
  "full_name": "Lena Ortiz",
  "email": "lena.ortiz@example.com",
  "phone": "+351 912 345 678",
  "location": "Porto, Portugal",
  "current_title": "Harbour Operations Lead",
  "years_experience": 9,
  "work_authorization": "EU citizen",
  "notice_period_weeks": 4,
  "desired_salary": { "amount": 68000, "currency": "EUR" },
  "skills": ["port logistics", "team leadership", "SAP", "safety audits"],
  "links": { "linkedin": "linkedin.com/in/lena-ortiz", "portfolio": null },
  "willing_to_relocate": true
}`,
  cold_math: `The first n odd numbers are 1, 3, 5, and so on up to 2n - 1.

Step 1. Write the sum: S = 1 + 3 + 5 + ... + (2n - 1).

Step 2. The k-th odd number is 2k - 1, so S = 2(1 + 2 + ... + n) - n.

Step 3. Use 1 + 2 + ... + n = n(n + 1) / 2. Then S = n(n + 1) - n = n^2.

Step 4. For n = 25, S = 25^2 = 625.

Check: the 25th odd number is 2(25) - 1 = 49. Pairing 1 with 49, 3 with 47 and so on gives 12 pairs of 50 plus the middle term 25, which is 600 + 25 = 625.

So the sum of the first 25 odd numbers is 625.`,
  code_edit: `Here is the refactor. The behavior is unchanged: a missing or inactive user still gives null, and an active user without roles still gives "guest".

\`\`\`ts
type User = {
  active?: boolean;
  roles?: string[];
} | null | undefined;

const GUEST_ROLE = "guest";

function primaryRole(user: User): string | null {
  if (!user) return null;
  if (!user.active) return null;

  const roles = user.roles ?? [];
  if (roles.length === 0) return GUEST_ROLE;

  return roles[0];
}

function describeAccess(user: User): string {
  const role = primaryRole(user);
  if (role === null) return "no access";
  if (role === GUEST_ROLE) return "read only";
  return \`full access as \${role}\`;
}
\`\`\`

The nested ifs became guard clauses, so each exit sits next to the condition that causes it. The name f became primaryRole and r went away, because every branch now returns directly. The guest string lives in one constant, and describeAccess shows how a caller reads the result.`,
  cover_letter: `Dear Hiring Team,

I am writing to apply for the Platform Engineer role at Northwind Logistics. For the past six years I have built and run the systems that move freight data between carriers, warehouses and customers, most recently as the lead engineer on a routing service that handles about two million events a day.

Two things in your posting stood out to me. You want someone who can make an old system faster without a rewrite, and you care about the people who are on call. At my current company I cut the p95 latency of our dispatch API from 900 ms to 140 ms by fixing three slow queries and adding a cache, and I rewrote our runbooks so a new engineer could handle a page alone in their first month.

I would be glad to talk about how I could help your team do the same.

Kind regards,
Maya Chen`,
  essay: `A public library is one of the few places left where nobody expects you to buy anything. You can walk in, sit down, read for three hours and leave, and that is exactly what the building is for. That simple fact makes it unusual, and it is also why libraries matter more now than they did twenty years ago.

Most of the information we use each day arrives through services that are paid for by our attention. A library works the other way around. It collects books, archives and quiet space, then hands them out with no strings attached. A student without a laptop can finish homework there, a job seeker can print a résumé, and a retired engineer can finally read the history of the bridge she helped design.

Funding a library is not charity. It is a bet that a town is better off when anyone can learn anything, at any age, for free.`,
  cold_general: `The sky looks blue because air scatters short wavelengths of sunlight much more than long ones. This is called Rayleigh scattering, and its strength grows roughly with the fourth power of frequency, so blue light is scattered about five times more than red.

When you look at any part of the sky away from the sun, you see that scattered light coming toward you from every direction, and it is mostly blue. At sunset the light crosses far more air, the blue is scattered away before it reaches you, and the reds and oranges are left.`,
};

// Rough BPE-shaped pieces: words with their leading space, single digits, punctuation runs, newlines.
const PIECE = /'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\n+| +/gu;

/** Cut text into exactly n pieces that join back to the text, merging or splitting the rough pieces as needed. */
export function splitTokens(text: string, n: number): string[] {
  const out: string[] = [];
  for (const p of text.match(PIECE) ?? [text]) {
    // Long words become two subword pieces, the way a 64k BPE vocabulary tends to cut them.
    if (p.trim().length > 9) { const cut = Math.ceil(p.length / 2); out.push(p.slice(0, cut), p.slice(cut)); } else out.push(p);
  }
  while (out.length > n && out.length > 1) {
    // Merge the shortest adjacent pair, which reads most like a single real token.
    let best = 0, bestLen = Infinity;
    for (let i = 0; i < out.length - 1; i++) { const l = out[i]!.length + out[i + 1]!.length; if (l < bestLen) { bestLen = l; best = i; } }
    out.splice(best, 2, out[best]! + out[best + 1]!);
  }
  while (out.length < n) {
    let best = 0;
    for (let i = 1; i < out.length; i++) if (out[i]!.length > out[best]!.length) best = i;
    const p = out[best]!;
    if (p.length < 2) { out.push(''); continue; }
    const cut = Math.ceil(p.length / 2);
    out.splice(best, 1, p.slice(0, cut), p.slice(cut));
  }
  return out;
}
