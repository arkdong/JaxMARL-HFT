% LaTeX PAV klasse voor bachelor thesis
% Onderdeel van het LaTeX template pakket Practicum Academische Vaardigheden

% Voor readme en meest recente versie, zie
% https://gitlab-fnwi.uva.nl/informatica/LaTeX-template.git

% Geschreven door Rein van den Boomgaard, Robert van Wijk, Stephan van Schaik, 
% Willem Vermeulen en Stephen Swatman.

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{uva-inf-bachelor-thesis}[2016/04/03 Version 0.3]
\LoadClass[a4paper,openright,notitlepage]{report}

\DeclareOption*{\PassOptionsToClass{\CurrentOption}{report}}
\ProcessOptions\relax

\RequirePackage{graphicx}
\RequirePackage[svgnames]{xcolor}
\RequirePackage{rotating}
\RequirePackage[sf]{titlesec}
\RequirePackage{url}
\RequirePackage[pdfusetitle]{hyperref}
\RequirePackage[scale={0.7,0.8}]{geometry}

\def\supervisors#1{\gdef\@supervisors{#1}}
\def\signedby#1{\gdef\@signedby{#1}}

\titleformat{\chapter}[display]
{\sffamily\raggedleft
\titlerule\vspace{1pc}}
{\vspace{1ex}\Large \MakeUppercase{\chaptertitlename}\ \thechapter}
{3ex}
{\Huge}
[\vspace{1pc}\titlerule]

\renewcommand{\maketitle}{
    \begin{titlepage}
    \thispagestyle{empty}
    \setlength{\parindent}{0pt}
    \sffamily

    \noindent
    \colorbox{LightGray}{%
        \begin{minipage}[t][0.92\textheight][b]{2cm}
            \centering
            \makebox[2cm][c]{%
                \rotatebox{90}{%
                    \scshape\Huge\textcolor{DarkGray}{%
                        Informatica --- Universiteit van Amsterdam}}}
            \vspace*{1cm}
        \end{minipage}}%
    \hspace{1cm}%
    \begin{minipage}[t][0.92\textheight][t]{0.68\textwidth}
        \vspace*{1cm}
        {\large\scshape Bachelor Informatica\par}
        \vspace{2ex}
        \includegraphics[height=1cm]{logoUvA_en}

        \vspace*{5.5cm}
        {\Huge \@title\par}

        \vspace*{2.5cm}
        {\Large \@author\\[3pc]\@date\par}

        \vfill
        \begin{description}
        \item[\sffamily Supervisor(s):] \@supervisors
        \item[\sffamily Signed:] \@signedby
        \end{description}
        \vspace*{1cm}
    \end{minipage}
    \end{titlepage}

    \cleardoublepage
}
