"""Label every paper with subtopics from the official ISMIR 2026 subject areas.

    python pipeline/topics.py        -> data/topics.csv

The areas follow the submission form; subtopics that overlap or have almost no papers are merged
(the "official" column of TAXONOMY says from what). For each subtopic, papers whose title matches
its pattern are examples, papers that never mention it are counter-examples, and a classifier on
the paper's text learns the rest. A paper gets one main subtopic and up to two more.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
SRC = ROOT / "data" / "ismir_all_papers_2000_2026.csv"
# area, subtopic, official subject areas it covers, pattern, weight when choosing the main subtopic
TAXONOMY = [
    ("Analysis tasks", "Alignment and score following", "alignment, synchronization, and score following", r"align\w*|synchroni[sz]\w*|score.follow\w*|time.warping|page.turn\w*|audio.to.score", 1),
    ("Analysis tasks", "Classification and tagging", "automatic classification", r"auto\w*.?tag\w*|music tagging|tag (?:prediction|propagation|annotation)\w*|(?:audio|music|automatic|multi.?label|signal) classif\w+|semantic annotation", .85),
    ("Analysis tasks", "Fingerprinting and cover songs", "fingerprinting", r"fingerprint\w*|cover.?song\w*|covers?\b|version (?:identif|detect)\w*|musical versions?|audio identification|plagiari\w+|sample identification|duplicate\w*|remix\w* detect\w*", 1.05),
    ("Analysis tasks", "Search and indexing", "indexing and querying; music retrieval systems", r"quer(?:y|ies|ying)|index(?:ing|es)?\b|humm(?:ing|ed)|search\w*|retrieval system\w*|retrieval method\w*|melod\w+ retrieval|polyphonic music retrieval|music retrieval (?:using|with|based|by)", .9),
    ("Analysis tasks", "Transcription", "music transcription and annotation", r"transcri(?:ption|bing|be|bed)\w*|multi.?pitch|multiple.?f0|multi.?f0|note tracking|polyphonic pitch|pitch (?:estimation|tracking|detection)|onset detection|f0 estimation|fundamental frequency", 1),
    ("Analysis tasks", "Optical music recognition", "optical music recognition", r"optical music|omr\b|sheet music (?:image|recog)\w*|staff.?(?:line|detect|remov)\w*|handwritten|score images?|music(?:al)? (?:document|notation) (?:recogn|image|analysis)\w*|notehead\w*", 1.15),
    ("Analysis tasks", "Pattern discovery", "pattern matching and detection", r"patterns?\b|pattern.(?:match|discover|detect|min)\w*|motif\w*|repeat(?:ed|ing)\b|repetition\w*|string matching|n.?grams?", .85),
    ("Analysis tasks", "Similarity", "similarity metrics", r"similarit\w*|distance measures?|dissimilar\w*|metric learning|nearest.neighbou?r\w*", .85),
    ("Analysis tasks", "Source separation", "sound source separation", r"separat(?:ion|ing|ed?|or)\w*|unmix\w*|demix\w*|stem\b|stems\b|accompaniment (?:extraction|removal)|vocal (?:removal|extraction)", 1.1),
    ("Musical features and properties", "Expression and performance", "expression and performative aspects of music", r"express(?:ive|ion|ivity|iveness)\w*|perform(?:er|ers)\b|(?:piano|music|musical|live|human|virtuos\w+|solo|jazz|pianists?.?) performances?|rubato|micro.?timing|key velocity|timing deviations?|performance (?:analysis|render|model|practice|style|error|tim)\w*|vibrato|playing technique\w*|dynamics|pedal\w*|fingering\w*", .95),
    ("Musical features and properties", "Harmony, chords and tonality", "harmony, chords and tonality", r"chords?\b|chordal|harmon(?:y|ic|ies|i[sz]ation|i[sz]\w+)\b|tonal\w*|keys? (?:detect|estimat|find|recog|modulat)\w*|musical key|key.?finding|cadence\w*|modulation\w*|counterpoint|roman numeral\w*|voice.leading|tuning", 1),
    ("Musical features and properties", "Melody", "melody and motives", r"melod\w+|tunes?\b|monophonic|contours?\b", .9),
    ("Musical features and properties", "Emotion and mood", "musical affect, emotion and mood", r"emotion\w*|moods?\b|affect(?:ive)?\b|valence|arousal", 1.15),
    ("Musical features and properties", "Genre and style", "musical style and genre", r"genres?\b|sub.?genre\w*|musical styles?|music styles?|styles?\b|stylistic|composer (?:identif|classif|recog|attrib|style)\w*|styl\w+ (?:classif|analysis|recog)\w*|authorship", 1),
    ("Musical features and properties", "Representation learning", "representation learning; representations of music", r"representations?\b|embeddings?\b|pre.?train\w*|self.?supervis\w*|contrastive|foundation models?|transfer learning|feature learning|unsupervised (?:feature )?learning|disentangl\w*|few.?shot|tokeni[sz]\w*|deep (?:content|features)", .85),
    ("Musical features and properties", "Rhythm, beat and tempo", "rhythm, beat, tempo", r"rhythm\w*|beats?\b|down.?beats?\w*|tempo\w*|met(?:er|re|rical)\b|tatum\w*|syncopat\w*|groove\w*|swing\b|tapping|bpm", 1.05),
    ("Musical features and properties", "Structure and form", "structure, segmentation, and form; music summarization", r"structur(?:e|es|al)\b|segment\w*|boundar(?:y|ies)|thumbnail\w*|summari[sz]\w*|musical form|sections?\b|chorus\w*|verse|phrases?\b|self.similarity|highlights?\b|hierarch\w+", .95),
    ("Musical features and properties", "Timbre and instruments", "timbre, instrumentation, and singing voice", r"timbr\w*|source identification|instruments?\b|instrumentation|instrument (?:recogn|classif|identif|detect)\w*|drums?\b|drumm\w+|percussi\w+|guitar\w*|violin\w*|orchestra\w*|tabla|cymbal\w*|flutes?\b|woodwind\w*", .95),
    ("Musical features and properties", "Singing voice", "timbre, instrumentation, and singing voice", r"sing(?:er|ers|ing)\b|vocal(?!oid)\w*|(?:human|solo|sung|speaking|lead|choir) voices?|voice (?:quality|type|convers|classif|activity|timbre)\w*|vocalist\w*|choir\w*|choral", 1.02),
    ("Generative tasks and creativity", "Music generation", "artistically-inspired generative tasks; computational creativity; interactions; real-time considerations", r"generat(?:ion|ing|ive|ed?|or)\b(?! of (?:playlist|finger))|compos(?:ing|ition)\b|improvis\w*|accompaniment (?:generat|system)\w*|inpainting|infilling|harmoni[sz]ation|text.to.music|variational|transformer.based|continuation|co.?creat\w*|creativ\w+|algorithmic composition", 1),
    ("Generative tasks and creativity", "Audio synthesis and transformation", "music and audio synthesis; transformations", r"synthes(?:is|i[sz]\w*)|vocoder\w*|(?:timbre|style|audio|tone) (?:transfer|conversion|manipulation)|sound (?:design|generat|match)\w*|audio (?:generat|effect|codec|edit)\w*|neural audio|ddsp|waveform\w*|diffusion|mixing\b|mastering\b|mashup\w*|reverb\w*|audio effects?", .98),
    ("Generative tasks and creativity", "Tools for artists", "human-AI co-creativity; tools for artists; creative practice; creativity and learning; music composition, performance, and production", r"musicians?\b|producers?\b|production|\bdj\b|djs\b|dj.\w+|artists?.(?:in|tool|centered)\w*|co.?creat\w*|live coding|songwrit\w*|composers?.(?:tool|assist)\w*|creative (?:practice|tool|process|work)\w*|sampl(?:e|es|er) (?:retriev|librar|search|brows)\w*|loops?\b|studio", .92),
    ("Applications", "Digital libraries and archives", "digital libraries and archives; music heritage and preservation", r"librar(?:y|ies)\b|archiv\w+|preserv\w*|heritage|catalog\w*|collections?\b.(?:manag|digit)\w*|digiti[sz]\w*|incipit\w*|manuscripts?|historical recordings?|thematic catalogues?|librarians?", 1),
    ("Applications", "Recommendation and playlists", "music recommendation and playlist generation; personalization; business and marketing", r"recommend\w*|playlists?\b|personali[sz]\w*|collaborative filter\w*|streaming|cold.?start|next.song|hit (?:song|prediction)\w*|popularity|discovery", 1.1),
    ("Applications", "Education and health", "music training and education; music and health, well-being and therapy", r"educat\w*|learners?\b|teach\w*|student\w*|school|children|practi[cs]e\b|practicing|tutor\w*|pedagog\w*|therap\w*|health\w*|well.?being|difficulty|exercise|running|skill\w*|play.?along|assessment", 1),
    ("Applications", "Video and multimodal systems", "music videos, multimodal music systems; multimodality; gaming, augmented/virtual reality; robotics", r"multi.?modal\w*|cross.?modal\w*|videos?\b|visual\b|audio.?visual|(?<!score )images?\b(?!.recog)|album (?:cover|art)\w*|robot\w*|games?\b|virtual reality|gestures?|dance\w*|text.(?:and|to).(?:audio|music)|captioning|caption\w*|language models?|question answering", .92),
    ("Cognitive and user-centered MIR", "Perception and cognition", "perception and cognition; user behavioral and physiological responses; creativity and cognition", r"percept\w*|perceiv\w*|cogniti\w*|listening (?:test|experiment)\w*|eeg|brain\w*|physiolog\w*|psycho\w*|human (?:judg|percep|listen)\w*|memory|memorability|expectation\w*|familiar\w*|attention of listeners", 1),
    ("Cognitive and user-centered MIR", "Interfaces and interaction", "human-computer interaction; music interfaces and services", r"interfaces?\b|interact\w*|brows(?:ing|er)\w*|visuali[sz]\w*|sonif\w*|navigat\w*|explor(?:ation|ing|er)\b(?= (?:music|of (?:music|large)|collection|interface)\w*)|tangible|mobile|user experience|music player\w*|islands of music|self.organi\w*", .98),
    ("Cognitive and user-centered MIR", "Listeners and users", "user modeling; user-centered evaluation; user behavioral and physiological responses", r"users?\b(?!.interface)|listeners?\b|listening (?:habit|behaviou?r|histor|context|session|pattern|preference|event)\w*|music (?:taste|preference|consumption|need|seeking)\w*|preferences?|demographic\w*|survey of|personality|information.(?:need|seeking)\w*|gender|everyday", .95),
    ("Computational musicology", "Ethnomusicology and music traditions", "computational ethnomusicology", r"ethnomusic\w*|folk\w*|traditional|raa?gas?\b|makams?\b|maqams?\b|carnatic|hindustani|indian\b|turkish|chinese|jingju|opera\b|flamenco|african?\b|afro\w*|iranian|persian|arab\w*|dastgah\w*|gamelan|korean|gugak|world music|non.western|cross.cultur\w*|cultur\w+|candombe|samba|irish|georgian|ethiopian|brazil\w*|colombian|greek|tarana|guqin|pansori|tabla|jazz (?:culture)|latin music", 1.12),
    ("Computational musicology", "Music theory and corpus studies", "computational music theory and musicology; digital musicology; mathematical music theory; systematic musicology", r"musicolog\w*|corpus (?:stud|analy)\w*|corpus.based|music theor\w*|theor(?:y|etic|etical)\b|schenker\w*|schema\w*|counterpoint|fugues?\b|bach\b|beethoven|mozart|chopin|haydn|palestrina|josquin|renaissance|medieval|sonata\w*|string quartets?|symphon\w*|quantitative analys\w*|large.scale analys\w*|evolution of|(?:computational|statistical) (?:analysis|stud)\w*|mensural|chant\b|chants\b|mathematic\w*|geometr\w*|jazz solos?|influence", .95),
    ("Evaluation, datasets and ethics", "Datasets and annotation", "novel datasets and use cases; annotation protocols", r"data.?sets?\b|databases?\b|corpus\b|corpora\b|collection of\b|annotat\w+|ground.?truth|benchmark\w*|crowd.?sourc\w*|open data", .82),
    ("Evaluation, datasets and ethics", "Evaluation and reproducibility", "evaluation methodology; evaluation metrics; qualitative evaluations; reproducibility", r"evaluat\w*|reproducib\w*|mirex|metrics?\b(?! learning)|benchmark\w*|validity|reliab\w*|robustness|adversarial (?:example|attack)\w*|(?:python|software|open.source) (?:library|package|toolbox|framework|librar)\w*|toolbox|toolkit|framework for (?:mir|music information)\w*|librosa|essentia|jmir|marsyas|state of the art|glass ceiling|horse|inter.?annotator|agreement", .9),
    ("Evaluation, datasets and ethics", "Ethics and the MIR community", "responsibility and ethics in MIR (all subtopics)", r"ethic\w*|fair(?:ness)?\b|bias\w*|legal\w*|copyright\w*|societ\w+|sustainab\w*|carbon|energy consumption|privacy|philosoph\w*|(?:mir|ismir|music information retrieval) (?:community|research|literature|conference|field)|future of (?:mir|music information)\w*|challenges (?:in|for|of) (?:mir|music information)\w*|music (?:ir|information retrieval)\b.{0,4}(?:past|:)|past, present|roadmap|grand challenge\w*|interdisciplin\w*|bibliometric\w*|responsib\w*|deepfake\w*|ai.generated|weird\b|years of|decolon\w*|gender", 1),
    ("MIR data fundamentals", "Lyrics and text", "lyrics and other textual data; web mining, and natural language processing", r"lyric\w*|words\b|natural language|reviews?\b|twitter|tweets?|blogs?\b|text (?:mining|analysis|classif)\w*|web.?min\w*|web.based|wikipedia|from the web|social (?:media|tag|network)\w*|language identif\w*|explicit", 1),
    ("MIR data fundamentals", "Metadata and linked data", "metadata, tags, linked data, and semantic web", r"metadata|linked data|semantic web|ontolog\w*|knowledge (?:graph|base)\w*|tags\b|folksonom\w*|musicbrainz|identifiers?|rdf|entity|disambiguat\w*|artist (?:network|relation|similar)\w*|discogs", 1),
    ("MIR data fundamentals", "Symbolic music and encoding", "symbolic music processing", r"symbolic|midi\b|musicxml|\bmei\b|encod(?:ing|er)s?\b(?= (?:music|format|initiative|scores?|of music))|music encoding|notation\w*|humdrum|kern\b|score (?:encoding|format|representation|library|quality|follow)\w*|voice (?:separation|and staff)|polyphonic voices|voice assignment|engrav\w*|digital scores?|tablature\w*|note spelling|pitch spelling|quantization|partwise", .85),
    ("MIR data fundamentals", "Audio signal processing", "music signal processing", r"signal (?:processing|analysis)|spectr\w+|filter.?bank\w*|wavelet\w*|constant.?q|time.frequency|mfccs?|cepstr\w*|audio features?|matrix factori[sz]\w*|nmf\b|scattering|sparse|transient\w*|phase\b|loudness|audio quality|compress(?:ed|ion)\b|mp3|equali[sz]\w*|low.level", .8),
]
NAMES = [t[1] for t in TAXONOMY]


def label(df, M):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    title, abstract = df["Title"].fillna("").astype(str), df["Abstract"].fillna("").astype(str)
    tf = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), stop_words="english").fit_transform(title + ". " + title + ". " + abstract)
    X = np.hstack([M, TruncatedSVD(250, random_state=1987).fit_transform(tf)])
    score, weight = np.zeros((len(df), len(TAXONOMY))), np.array([t[4] for t in TAXONOMY])
    for j, (_, name, _, rx, _) in enumerate(TAXONOMY):
        rx = re.compile(r"\b(?:" + rx + ")", re.I)
        t = title.map(lambda s: bool(rx.search(s))).values
        a = abstract.map(lambda s: len(rx.findall(s))).values
        use = t | (a == 0)
        clf = LogisticRegression(alpha=1 / 3, class_weight="balanced", max_iter=2000)
        p = np.zeros(len(df))
        p[use] = cross_val_predict(clf, X[use], t[use], cv=5, method="predict_proba")[:, 1]
        if (~use).any():
            p[~use] = clf.fit(X[use], t[use]).predict_proba(X[~use])[:, 1]
        score[:, j] = .5 * p + .38 * t + .12 * np.minimum(a, 3) / 3
    return score, weight


def choose(score, weight):
    rows = []
    for s in score:
        main = int(np.argmax(s * weight))
        more = [int(j) for j in np.argsort(-s * weight) if j != main and s[j] >= .5][:2]
        rows.append([main, *more])
    return rows


def main():
    df = pd.read_csv(SRC)
    emb = np.load(SRC.with_suffix(".embeddings.npz"))
    assert (emb["links"] == df["Link"].values).all()
    M = emb["title"] + emb["abstract"]
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    score, weight = label(df, M)
    pick = choose(score, weight)
    out = pd.DataFrame({"Link": df["Link"], "topic": [NAMES[p[0]] for p in pick], "also": ["|".join(NAMES[j] for j in p[1:]) for p in pick],
                        "score": [round(float(score[i, p[0]]), 2) for i, p in enumerate(pick)]})
    out.to_csv(ROOT / "data" / "topics.csv", index=False)
    n, m = out["topic"].value_counts(), pd.Series([NAMES[j] for p in pick for j in p]).value_counts()
    for area, name, *_ in TAXONOMY:
        print(f"{area:32} {name:38} {n.get(name, 0):4} main {m.get(name, 0):4} in all")


if __name__ == "__main__":
    main()
