import type { Metadata } from 'next';
import { Barlow_Condensed, Plus_Jakarta_Sans, JetBrains_Mono } from 'next/font/google';
import './globals.css';

const barlowCondensed = Barlow_Condensed({
  subsets: ['latin'],
  weight: ['600', '700'],
  variable: '--font-display',
});

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ['latin'],
  weight: ['400', '500', '600', '700'],
  variable: '--font-sans',
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-mono',
});

export const metadata: Metadata = {
  title: 'Aegis Physics Combat Sandbox',
  description:
    'Modular 3D articulated physics combat simulator with 240Hz Rapier3D dynamics, edge-aligned HEMA blade mechanics, physical disarms, armor zones, and RL observation telemetry.',
  openGraph: {
    title: 'Aegis Physics Combat Sandbox',
    description:
      'Modular 3D articulated physics combat simulator with 240Hz Rapier3D dynamics, edge-aligned HEMA blade mechanics, physical disarms, armor zones, and RL observation telemetry.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Aegis Physics Combat Sandbox',
    description:
      'Modular 3D articulated physics combat simulator with 240Hz Rapier3D dynamics, edge-aligned HEMA blade mechanics, physical disarms, armor zones, and RL observation telemetry.',
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${barlowCondensed.variable} ${plusJakarta.variable} ${jetbrainsMono.variable}`}
    >
      <body
        className="bg-[#121417] text-[#F1F3F5] font-sans antialiased overflow-hidden selection:bg-amber-500/30"
        suppressHydrationWarning
      >
        {children}
      </body>
    </html>
  );
}
