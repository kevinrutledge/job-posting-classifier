// Load the classify Service from inside the cluster, one posting a request, ramping until the HPA adds pods.
import http from "k6/http";
import { check } from "k6";

const postings = JSON.parse(open("/scripts/postings.json"));

export const options = {
  stages: [
    { duration: "1m", target: 2 },
    { duration: "1m", target: 6 },
    { duration: "4m", target: 6 },
    { duration: "1m", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.01"],
  },
};

export default function () {
  const posting = postings[(__VU * 1000 + __ITER) % postings.length];
  const response = http.post(`${__ENV.TARGET}/classify`, JSON.stringify({ postings: [posting] }), {
    headers: { "Content-Type": "application/json" },
    timeout: "60s",
  });
  check(response, { "status is 200": (r) => r.status === 200 });
}
