// Site-wide text that used to live in Hugo's widget files (about, experience, education,
// certificates, contact) and author pages. Edit here to change the home page and footer.

export const site = {
  name: 'Mokhles Bouzaien',
  role: 'Software Engineer',
  email: 'contact@bouzaien.com',
  description:
    'Software engineer in Paris building Java backends, data pipelines and full-stack web applications.',
  links: {
    linkedin: 'https://www.linkedin.com/in/mokhles-bouzaien/',
    github: 'https://github.com/bouzaien',
    soundcloud: 'https://soundcloud.com/muka_bzn',
    cv: '/files/cv.pdf',
  },
};

export const about = {
  headline: 'I build software people actually use.',
  bio: [
    "I'm a software engineer at Dassault Systèmes in Paris, working on Java backends and large-scale data pipelines (Spring Boot, Kafka, HBase) for a platform that indexes more than 50 million industrial components.",
    'I also design and build full-stack web applications, from real-time collaborative apps to offline-first PWAs.',
  ],
};

export type Job = {
  title: string;
  company: string;
  url: string;
  location: string;
  start: string; // YYYY-MM
  end?: string; // YYYY-MM, empty for current
  intro?: string;
  bullets?: string[];
};

export const experience: Job[] = [
  {
    title: 'Software Engineer',
    company: 'Dassault Systèmes',
    url: 'https://www.3ds.com/',
    location: 'Paris, France',
    start: '2021-11',
    intro: 'PartSupply / PartSupplyContent, within the 3DEXPERIENCE platform:',
    bullets: [
      'Building and maintaining a cloud platform that processes and enriches industrial component catalogs: more than 50 million components stored and indexed (metadata, 3D signatures, thumbnails, 3D geometry).',
      'TraceParts integration: REST client, incremental crawl jobs and catalog synchronization.',
      'Evolving backend APIs (user preferences, configurable attributes, component comparison) and processing pipelines (Java, Spring Boot, HBase, Kafka).',
      'Operational monitoring probes (Kafka lag, pipeline health) and production incident fixes.',
      'Unit and integration tests, performance optimizations and data migrations.',
    ],
  },
  {
    title: 'Big Data Engineer Trainee',
    company: 'Dassault Systèmes',
    url: 'https://www.3ds.com/',
    location: 'Paris, France',
    start: '2021-03',
    end: '2021-08',
    intro:
      'Developing a pipeline for processing, storing and enriching data of mechanical and electronic components on a very large scale. Identifying similar characteristics of different components in order to facilitate navigation, suggestion or comparison of content.',
  },
  {
    title: 'Artificial Intelligence Trainee',
    company: 'EURECOM',
    url: 'https://www.eurecom.fr/en',
    location: 'Biot, France',
    start: '2020-07',
    end: '2020-08',
    intro:
      'Using the "ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks" code made available by the authors for the task of video summarization, which is a binary classification task requiring to label video segments as salient or not salient.',
  },
  {
    title: 'French Summer School Counselor',
    company: 'IMT Atlantique',
    url: 'https://www.imt-atlantique.fr/en',
    location: 'Brest, France',
    start: '2019-07',
    end: '2019-08',
    intro:
      'Managing the daily activities of 57 students with 14 different nationalities during their one-month French intensive course camp at IMT Atlantique in Brest. That includes organizing cultural activities and trips, sports activities and occasional thematic parties.',
  },
  {
    title: 'Software Developing Trainee',
    company: 'Imeon Energy',
    url: 'https://imeon-energy.com/',
    location: 'Brest, France',
    start: '2019-02',
    end: '2019-03',
    bullets: [
      'Software development: specific modules to monitor solar panel usage.',
      'Web development: designing, implementing and managing a graphical interface (HTML5, jQuery, SQLite).',
    ],
  },
];

export const education = [
  { course: 'Engineering Degree (MSc), Data Science track, GPA 3.89/4', institution: 'IMT Atlantique & EURECOM', years: '2018 to 2021' },
  { course: 'Swiss-European Mobility Programme, Computer Science', institution: 'ETH Zürich', years: '2020 to 2021' },
  { course: 'Preparatory Classes in Mathematics & Physics', institution: 'IPEST, Tunis', years: '2016 to 2018' },
];

export const certificates = [
  {
    title: 'Data Mining with Weka',
    organization: 'Future Learn',
    organizationUrl: 'https://www.futurelearn.com/',
    url: 'https://www.futurelearn.com/courses/data-mining-with-weka',
    date: '2020-05',
    description:
      'This course is an introduction to practical data mining using the Weka workbench. It dispels the mystery that surrounds the subject. It explains the principles of popular algorithms and shows how to use them in practical applications.',
  },
  {
    title: 'XML and XML Schema Definition in easy steps',
    organization: 'Skillshare',
    organizationUrl: 'https://www.skillshare.com',
    url: 'https://www.skillshare.com/classes/XML-and-XML-Schema-Definition-in-easy-steps/1736768283',
    date: '2020-05',
    description:
      'This course is primarily targeted at students needing to understand the syntax and concepts behind XML and XML Schemas. This course is also for anyone who want to learn how to use XML Schemas to define the structure of XML languages and how to validate XML documents against XML schemas.',
  },
  {
    title: 'Automate the Boring Stuff with Python Programming',
    organization: 'Udemy',
    organizationUrl: 'https://www.udemy.com',
    url: 'https://www.udemy.com/course/automate/',
    certificateUrl: 'https://www.udemy.com/certificate/UC-Q3WLS98C/',
    date: '2019-07',
    description: 'A practical programming course for office workers, academics, and administrators who want to improve their productivity.',
  },
  {
    title: 'Introduction to Data Science in Python',
    organization: 'Coursera',
    organizationUrl: 'https://www.coursera.org',
    url: 'https://www.coursera.org/learn/python-data-analysis',
    certificateUrl: 'https://coursera.org/account/accomplishments/verify/KWTYVM29GX5Z',
    date: '2019-02',
    description:
      'The course will introduce data manipulation and cleaning techniques using the popular python pandas data science library, along with tutorials on how to use functions such as groupby, merge, and pivot tables effectively. By the end of this course, students will be able to take tabular data, clean it, manipulate it, and run basic inferential statistical analyses.',
  },
  {
    title: 'ASSOCIATE - Mechanical Design',
    organization: 'VirtualTester Online, Tangix Design & Development AB',
    certificateUrl:
      'https://cv.virtualtester.com/qr/?b=SLDWRKS&i=C-K2Y39QGNHC&fbclid=IwAR0Rt6ZzFqoM8jNh5XngbZAXW-l7fLnBVZKRWWt0Y9xAc_xVb5IfMMsUl-I',
    date: '2017-08',
    description: 'The CSWA certification is proof of SOLIDWORKS® expertise with cutting-edge skills that businesses seek out and reward.',
  },
  {
    title: 'Finalist of French Competition For Mathematical And Logical Games',
    organization: 'Fédération Française des Jeux Mathématiques',
    organizationUrl: 'https://www.ffjm.org/',
    url: 'https://www.ffjm.org/upload/fichiers/FinaleInternationale/CLASSEMENT-total-28-aout.pdf',
    date: '2015-08',
    description: 'I was ranked 19/39 during the finals of the French Competition For Mathematical And Logical Games in Aug. 2015 in Paris.',
  },
] as { title: string; organization: string; organizationUrl?: string; url?: string; certificateUrl?: string; date: string; description: string }[];

// Co-authors credited on posts and school projects (from the old /authors/ pages).
export const coauthors: Record<string, string> = {
  'majdi-khaldi': 'Majdi Khaldi',
  'mahdi-kallel': 'Mahdi Kallel',
  'rami-henia': 'Rami Henia',
  'ruben-van-der-ham': 'Ruben Van Der Ham',
  'youssef-doubli': 'Youssef Doubli',
};

// Courses sidebar, in the same order as the old site's menu.
export const courseNav = [
  { id: 'overview', label: 'Overview' },
  { id: 'ethz', label: 'ETH Zürich', children: ['ethz/fall2020'] },
  { id: 'eurecom', label: 'EURECOM', children: ['eurecom/fall2019', 'eurecom/spring2020'] },
  { id: 'imt', label: 'IMT Atlantique', children: ['imt/fall2018', 'imt/spring2019'], noPage: true },
];

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
export function monthYear(ym: string) {
  const [y, m] = ym.split('-').map(Number);
  return `${MONTHS[m - 1]} ${y}`;
}
export function formatDate(d: Date) {
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}
