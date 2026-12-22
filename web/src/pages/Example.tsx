import { Link } from 'react-router-dom';
import Result from '../components/Result';
import { assess } from '../triage';

const answers = {
  danger: [],
  symptoms: ['dryness', 'itch'],
  area: 'face',
  duration: 'days',
  severity: 4,
};
export default function Example() {
  return (
    <div className="container page">
      <p className="example-note">
        <strong>Contoh hasil dari kasus rekaan.</strong> Pipi terasa kering dan gatal sejak dua hari
        lalu, setelah mencoba sabun baru. Tidak ada data yang dikirim.
      </p>
      <Result answers={answers} guidance={assess(answers)} />
      <div className="actions end">
        <Link className="button" to="/periksa">
          Periksa keluhanku
        </Link>
      </div>
    </div>
  );
}
