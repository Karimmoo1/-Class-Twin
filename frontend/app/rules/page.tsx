export const metadata = { title: "Responsible use · Class Twin" };

const RULES: [string, string][] = [
  ["Only your own voice", "The twin speaks with a clone of your voice, made from a recording you consented to. Never clone anyone else."],
  ["Everyone knows", "Use it only in meetings where everyone knows it is running. Its display name must end with \"(AI twin)\"."],
  ["Never in your place", "Not for attendance, quizzes or exams, and not to attend a class instead of you."],
  ["You can always stop it", "The stop button cuts the audio in under a second and mutes the twin. In \"Ask me first\" mode nothing is spoken without your approval."],
  ["Voice and logs stay private", "Voice samples, the cloned voice and meeting logs (they contain other people's words) never go into a public repository."],
  ["Local only", "The server runs on 127.0.0.1 and accepts the dashboard on localhost only. Do not expose it to a network, because it can speak in your voice."],
];

export default function Rules() {
  return (
    <main className="shell">
      <header className="page-head"><h1>Responsible use</h1></header>
      <section className="rules-wrap">
        <ul className="rules-list">
          {RULES.map(([t, d]) => (
            <li key={t}><strong>{t}</strong><span className="muted" style={{ fontSize: 14 }}>{d}</span></li>
          ))}
        </ul>
      </section>
    </main>
  );
}
