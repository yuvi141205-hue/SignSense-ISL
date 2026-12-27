import { MessageCircle, GraduationCap, HeartHandshake, Briefcase } from 'lucide-react';

const HELPFUL_WAYS = [
  {
    icon: MessageCircle,
    bg: 'bg-[#F1ECFA]',
    iconColor: 'text-[#6D5CAE]',
    title: 'Everyday Communication',
    description:
      'Helps deaf and hard-of-hearing people communicate basic words and gestures with family, friends, and strangers who do not know sign language.',
  },
  {
    icon: GraduationCap,
    bg: 'bg-[#EAF6F2]',
    iconColor: 'text-[#3E8E7E]',
    title: 'Classrooms & Learning',
    description:
      'Makes it easier for students and teachers to practice signs together, add new vocabulary, and build more welcoming classrooms.',
  },
  {
    icon: HeartHandshake,
    bg: 'bg-[#FCEEF3]',
    iconColor: 'text-[#B8516D]',
    title: 'Hospitals & Public Spaces',
    description:
      'Supports quick understanding at clinics, banks, and service desks when a sign language interpreter is not immediately available.',
  },
  {
    icon: Briefcase,
    bg: 'bg-[#EDF3FC]',
    iconColor: 'text-[#4D77C4]',
    title: 'Workplaces & Inclusion',
    description:
      'Encourages smoother daily teamwork and helps remove small communication barriers in offices and community spaces.',
  },
];

export function AboutPage() {
  return (
    <div className="mx-auto flex w-full max-w-[920px] flex-col gap-8">
      <div className="text-center">
        <h1 className="font-display text-4xl font-semibold tracking-tight text-[#241F31] sm:text-5xl">
          About SignSense ISL
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-[#5F5774]">
          SignSense ISL recognizes hand gestures through a live camera and turns them into
          clear text on screen. It lets anyone detect signs right away and teach the system
          new custom signs tailored to their own communication needs.
        </p>
      </div>

      <section className="rounded-3xl border border-[#E5DDF4] bg-white p-6 shadow-[0_12px_40px_-20px_rgba(109,92,174,0.2)] sm:p-8">
        <h2 className="font-display text-2xl font-semibold text-[#241F31]">
          How this is helpful
        </h2>

        <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {HELPFUL_WAYS.map(({ icon: Icon, bg, iconColor, title, description }) => (
            <div key={title} className={`rounded-2xl p-5 ${bg}`}>
              <div className={`flex h-10 w-10 items-center justify-center rounded-xl bg-white/85 ${iconColor}`}>
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="mt-3.5 font-display text-lg font-medium text-[#241F31]">
                {title}
              </h3>
              <p className="mt-1.5 text-sm leading-relaxed text-[#554D68]">
                {description}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
