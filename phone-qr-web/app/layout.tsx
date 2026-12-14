import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mathadu Mallige · Phone companion",
  description: "Speak or type on your phone and send Kannada text to Mallige on your PC.",
  applicationName: "Mathadu Mallige",
  appleWebApp: { capable: true, title: "Mallige", statusBarStyle: "black-translucent" },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#123b33",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
