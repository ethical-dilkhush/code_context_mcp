package server

import (
	"fmt"
	"example.com/app/store"
)

// Server handles requests.
type Server struct {
	db *store.DB
}

type Handler interface {
	Handle(req string) error
}

type (
	ID   string
	Pair struct{ A, B int }
)

// Start runs the server.
func (s *Server) Start(port int) error {
	fmt.Println("starting")
	return s.db.Connect(port)
}

func NewServer(db *store.DB) *Server {
	return &Server{db: db}
}
