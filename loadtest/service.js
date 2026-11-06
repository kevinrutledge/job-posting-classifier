// Load the classifier Service from inside the cluster, one posting a request, ramping until the HPA adds pods, on
// /classify, then /embed, then /embed/query. /embed reads the title and the description and ignores the other fields,
// and /embed/query takes the posting's title as the search query.
import http from "k6/http";
import { check } from "k6";

const postings = JSON.parse(open("/scripts/postings.json"));

const ramp = [
  { duration: "1m", target: 2 },
  { duration: "1m", target: 6 },
  { duration: "4m", target: 6 },
  { duration: "1m", target: 0 },
];

export const options = {
  scenarios: {
    classify: { executor: "ramping-vus", stages: ramp, exec: "classify" },
    embed: { executor: "ramping-vus", stages: ramp, exec: "embed", startTime: "8m" },
    query: { executor: "ramping-vus", stages: ramp, exec: "query", startTime: "16m" },
  },
  thresholds: {
    "http_req_failed{scenario:classify}": ["rate<0.01"],
    "http_req_failed{scenario:embed}": ["rate<0.01"],
    "http_req_failed{scenario:query}": ["rate<0.01"],
    // a threshold on each scenario's duration makes k6 print the latency per scenario
    "http_req_duration{scenario:classify}": ["p(95)>=0"],
    "http_req_duration{scenario:embed}": ["p(95)>=0"],
    "http_req_duration{scenario:query}": ["p(95)>=0"],
  },
};

function post(route, body) {
  const response = http.post(`${__ENV.TARGET}/${route}`, JSON.stringify(body), {
    headers: { "Content-Type": "application/json" },
    timeout: "60s",
  });
  check(response, { "status is 200": (r) => r.status === 200 });
}

function posting() {
  return postings[(__VU * 1000 + __ITER) % postings.length];
}

export function classify() {
  post("classify", { postings: [posting()] });
}

export function embed() {
  post("embed", { postings: [posting()] });
}

export function query() {
  post("embed/query", { queries: [posting().title] });
}
